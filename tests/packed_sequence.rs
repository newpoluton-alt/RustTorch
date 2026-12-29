use std::{collections::BTreeMap, fs, path::PathBuf};

use rusttorch::{
    Device, Kind, Result, Tensor,
    nn::{RnnActivation, RnnConfig, VarStore, pack_padded_sequence, pad_packed_sequence},
};
use serde::Deserialize;

#[test]
fn packed_sequence_roundtrip_restores_order_and_gradients() -> Result<()> {
    let input = Tensor::arange(20, (Kind::Float, Device::Cpu))
        .view([4, 5])
        .set_requires_grad(true);
    let lengths = [2, 3, 1, 4];
    let packed: rusttorch::nn::PackedSequence =
        rusttorch::nn::pack_padded_sequence(&input, &lengths, true, false)?;
    assert_eq!(
        Vec::<f32>::try_from(rusttorch::nn::PackedSequence::data(&packed))?,
        [15., 5., 0., 10., 16., 6., 1., 17., 7., 18.]
    );
    let mut sizes = rusttorch::nn::PackedSequence::batch_sizes(&packed)?;
    assert_eq!(sizes.device(), Device::Cpu);
    assert_eq!(sizes.kind(), Kind::Int64);
    assert_eq!(Vec::<i64>::try_from(&sizes)?, [4, 3, 2, 1]);
    // Metadata copies cannot corrupt the lengths passed to native kernels.
    let _ = sizes.fill_(0);
    let order = rusttorch::nn::PackedSequence::sorted_indices(&packed)?.unwrap();
    let inverse = rusttorch::nn::PackedSequence::unsorted_indices(&packed)?.unwrap();
    assert_eq!(Vec::<i64>::try_from(&order)?, [3, 1, 0, 2]);
    assert_eq!(Vec::<i64>::try_from(&inverse)?, [2, 1, 3, 0]);
    let (padded, restored) = rusttorch::nn::pad_packed_sequence(&packed, false, -7., Some(6))?;
    assert_eq!(padded.size(), [6, 4]);
    assert_eq!(Vec::<i64>::try_from(&restored)?, lengths);
    padded.sum(Kind::Float).f_backward()?;
    for (batch, length) in lengths.into_iter().enumerate() {
        let b = batch as i64;
        for t in 0..6 {
            let value = if t < length {
                input.double_value(&[b, t])
            } else {
                -7.
            };
            assert_eq!(padded.double_value(&[t, b]), value);
            if t < 5 {
                assert_eq!(
                    input.grad().double_value(&[b, t]),
                    if t < length { 1. } else { 0. }
                );
            }
        }
    }

    let tokens = Tensor::arange(24, (Kind::Int64, Device::Cpu)).reshape([3, 2, 2, 2]);
    let sorted = pack_padded_sequence(&tokens, &[3, 3], false, true)?;
    assert!(sorted.sorted_indices()?.is_none());
    assert!(sorted.unsorted_indices()?.is_none());
    let (dense, _) = pad_packed_sequence(&sorted, false, 0., None)?;
    assert!(dense.equal(&tokens));
    Ok(())
}

#[test]
fn packed_recurrent_layers_preserve_states() -> Result<()> {
    let store = VarStore::new(Device::Cpu);
    let config = RnnConfig::new(2, 2);
    let rnn = config.build_rnn(&(store.root() / "rnn"), RnnActivation::Tanh)?;
    let gru = config.build_gru(&(store.root() / "gru"))?;
    let lstm = config.build_lstm(&(store.root() / "lstm"))?;
    let input = Tensor::randn([3, 4, 2], (Kind::Float, Device::Cpu)).set_requires_grad(true);
    let lengths = [1, 4, 2];
    let packed = pack_padded_sequence(&input, &lengths, true, false)?;
    let (a, h1) = rusttorch::nn::Rnn::forward_packed_t(&rnn, &packed, None, true)?;
    let (b, h2) = rusttorch::nn::Gru::forward_packed_t(&gru, &a, None, true)?;
    let (c, (h3, c3)) = rusttorch::nn::Lstm::forward_packed_t(&lstm, &b, None, true)?;
    for (output, state) in [(&a, h1), (&b, h2), (&c, h3)] {
        let (padded, _) = pad_packed_sequence(output, true, 0., None)?;
        assert_eq!(padded.size(), [3, 4, 2]);
        for (index, length) in lengths.into_iter().enumerate() {
            let last = padded.get(index as i64).get(length - 1);
            assert!(last.allclose(&state.get(0).get(index as i64), 1e-5, 1e-6, false));
        }
    }
    (c.data().square().sum(Kind::Float) + c3.square().sum(Kind::Float)).f_backward()?;
    assert!(store.variables().values().all(|p| p.grad().defined()));
    assert_eq!(
        input
            .grad()
            .get(0)
            .narrow(0, 1, 3)
            .abs()
            .max()
            .double_value(&[]),
        0.
    );
    Ok(())
}

#[test]
fn packed_sequence_rejects_invalid_lengths_and_states() -> Result<()> {
    let opts = (Kind::Float, Device::Cpu);
    let input = Tensor::ones([2, 3, 2], opts);
    for lengths in [&[][..], &[1], &[1, 2, 3], &[0, 2], &[-1, 3], &[1, 4]] {
        assert!(pack_padded_sequence(&input, lengths, true, false).is_err());
    }
    assert!(pack_padded_sequence(&input, &[1, 2], true, true).is_err());
    for x in [
        Tensor::new(),
        Tensor::ones([2], opts),
        Tensor::ones([2, 0], opts),
    ] {
        assert!(pack_padded_sequence(&x, &[1, 2], true, false).is_err());
    }
    let packed = pack_padded_sequence(&input, &[1, 2], true, false)?;
    for length in [-1, 0, 1, i64::MAX] {
        assert!(pad_packed_sequence(&packed, true, 0., Some(length)).is_err());
    }
    let store = VarStore::new(Device::Cpu);
    let lstm = RnnConfig::new(2, 3).build_lstm(&store.root())?;
    for invalid in [
        input.select(2, 0),
        input.to_kind(Kind::Double),
        Tensor::ones([2, 3, 4], opts),
    ] {
        let bad = pack_padded_sequence(&invalid, &[1, 2], true, false)?;
        assert!(lstm.forward_packed_t(&bad, None, false).is_err());
    }
    let valid = Tensor::zeros([1, 2, 3], opts);
    for bad in [
        Tensor::new(),
        valid.get(0),
        valid.to_kind(Kind::Double),
        Tensor::zeros([1, 3, 3], opts),
    ] {
        assert!(
            lstm.forward_packed_t(&packed, Some((&bad, &valid)), false)
                .is_err()
        );
        assert!(
            lstm.forward_packed_t(&packed, Some((&valid, &bad)), false)
                .is_err()
        );
    }
    let _ = packed.data().shallow_clone().f_resize_([1, 2])?;
    assert!(pad_packed_sequence(&packed, true, 0., None).is_err());
    assert!(lstm.forward_packed_t(&packed, None, false).is_err());
    Ok(())
}

#[derive(Deserialize)]
struct Record {
    shape: Vec<i64>,
    data: Vec<f32>,
}

impl Record {
    fn tensor(&self) -> Tensor {
        Tensor::from_slice(&self.data).reshape(&self.shape)
    }

    fn input(&self) -> Tensor {
        self.tensor().set_requires_grad(true)
    }

    fn check(&self, actual: &Tensor, name: &str) {
        assert!(actual.defined(), "missing {name}");
        assert_eq!(actual.size(), self.shape, "{name}");
        let expected = self.tensor();
        assert!(
            actual.allclose(&expected, 1e-5, 1e-6, false),
            "{name}: max difference {}",
            (actual - expected).abs().max().double_value(&[])
        );
    }
}

#[derive(Deserialize)]
struct Example {
    family: String,
    batch_first: bool,
    bidirectional: bool,
    layers: i64,
    bias: bool,
    projection: i64,
    dropout: f64,
    lengths: Vec<i64>,
    enforce_sorted: bool,
    input: Record,
    states: Vec<Record>,
    data: Record,
    batch_sizes: Vec<i64>,
    order: Option<Vec<i64>>,
    inverse: Option<Vec<i64>>,
    output: Record,
    dense: Record,
    final_states: Vec<Record>,
    input_grads: Vec<Record>,
    parameter_grads: BTreeMap<String, Record>,
}

fn check_example(case: Example) -> Result<()> {
    let store = VarStore::new(Device::Cpu);
    let config = RnnConfig::new(2, 3)
        .num_layers(case.layers)
        .bias(case.bias)
        .batch_first(case.batch_first)
        .bidirectional(case.bidirectional)
        .dropout(case.dropout)
        .projection(case.projection);
    let x = case.input.input();
    let states = case.states.iter().map(Record::input).collect::<Vec<_>>();
    let packed = pack_padded_sequence(&x, &case.lengths, case.batch_first, case.enforce_sorted)?;
    case.data.check(packed.data(), "packed input");
    rusttorch::manual_seed(127);
    let (output, finals) = match case.family.as_str() {
        "lstm" => {
            let model = config.build_lstm(&store.root())?;
            let initial = states.first().zip(states.get(1));
            rusttorch::manual_seed(541);
            let (output, (hidden, cell)) = model.forward_packed_t(&packed, initial, true)?;
            (output, vec![hidden, cell])
        }
        "gru" => {
            let model = config.build_gru(&store.root())?;
            rusttorch::manual_seed(541);
            let (output, hidden) = model.forward_packed_t(&packed, states.first(), true)?;
            (output, vec![hidden])
        }
        "relu" | "tanh" => {
            let activation = if case.family == "relu" {
                RnnActivation::Relu
            } else {
                RnnActivation::Tanh
            };
            let model = config.build_rnn(&store.root(), activation)?;
            rusttorch::manual_seed(541);
            let (output, hidden) = model.forward_packed_t(&packed, states.first(), true)?;
            (output, vec![hidden])
        }
        name => panic!("unexpected packed recurrent model {name}"),
    };
    assert_eq!(
        Vec::<i64>::try_from(output.batch_sizes()?)?,
        case.batch_sizes
    );
    assert_eq!(
        output
            .sorted_indices()?
            .map(Vec::<i64>::try_from)
            .transpose()?,
        case.order
    );
    assert_eq!(
        output
            .unsorted_indices()?
            .map(Vec::<i64>::try_from)
            .transpose()?,
        case.inverse
    );
    case.output.check(output.data(), "packed output");
    let (dense, lengths) = pad_packed_sequence(&output, !case.batch_first, -0.5, Some(6))?;
    assert_eq!(Vec::<i64>::try_from(lengths)?, case.lengths);
    case.dense.check(&dense, "restored output");
    let mut loss = dense.square().mean(Kind::Float);
    assert_eq!(finals.len(), case.final_states.len());
    for (state, expected) in finals.iter().zip(case.final_states) {
        expected.check(state, "final state");
        loss += state.square().mean(Kind::Float);
    }
    loss.f_backward()?;
    assert_eq!(states.len() + 1, case.input_grads.len());
    for (value, expected) in std::iter::once(x).chain(states).zip(case.input_grads) {
        expected.check(&value.grad(), "input or initial state gradient");
    }
    assert_eq!(store.variables().len(), case.parameter_grads.len());
    for (name, value) in store.variables() {
        case.parameter_grads[&name].check(&value.grad(), &name);
    }
    Ok(())
}

#[test]
#[ignore = "run through scripts/run-python-parity.sh"]
fn packed_sequence_python_parity() -> Result<()> {
    #[derive(Deserialize)]
    struct Reference {
        examples: Vec<Example>,
        lists: SequenceLists,
        rejections: Vec<String>,
    }
    let directory = PathBuf::from(
        std::env::var_os("RUSTTORCH_PYTHON_REFERENCE_DIR")
            .expect("run through scripts/run-python-parity.sh"),
    );
    let reference: Reference = serde_json::from_slice(
        &fs::read(directory.join("packed_sequence.json")).expect("read packed sequence fixture"),
    )
    .expect("parse packed sequence fixture");
    check_sequence_lists(reference.lists)?;
    assert_eq!(reference.examples.len(), 6);
    for case in reference.examples {
        check_example(case)?;
    }
    let opts = (Kind::Float, Device::Cpu);
    let x = Tensor::ones([2, 3, 2], opts);
    let batch = pack_padded_sequence(&x, &[1, 2], true, false)?;
    let store = VarStore::new(Device::Cpu);
    let lstm = RnnConfig::new(2, 3).build_lstm(&store.root())?;
    let valid = Tensor::zeros([1, 2, 3], opts);
    let bad = Tensor::zeros([1, 2, 4], opts);
    assert_eq!(reference.rejections.len(), 6);
    for rejection in reference.rejections {
        let rejected = match rejection.as_str() {
            "length_count" => pack_padded_sequence(&x, &[1], true, true).is_err(),
            "zero_length" => pack_padded_sequence(&x, &[2, 0], true, true).is_err(),
            "unsorted" => pack_padded_sequence(&x, &[1, 2], true, true).is_err(),
            "total_length" => pad_packed_sequence(&batch, false, 0., Some(1)).is_err(),
            "hidden_width" => lstm
                .forward_packed_t(&batch, Some((&bad, &valid)), true)
                .is_err(),
            "cell_width" => lstm
                .forward_packed_t(&batch, Some((&valid, &bad)), true)
                .is_err(),
            _ => panic!("unexpected rejection {rejection}"),
        };
        assert!(rejected, "expected rejection of {rejection}");
    }
    Ok(())
}

#[test]
fn sequence_lists_support_padding_and_permutations() -> Result<()> {
    let sequences = [
        Tensor::from_slice(&[1_i64]),
        Tensor::from_slice(&[2_i64, 3]),
        Tensor::from_slice(&[4_i64, 5, 6]),
    ];
    let left =
        rusttorch::nn::pad_sequence(&sequences, true, -1., rusttorch::nn::PaddingSide::Left)?;
    let right =
        rusttorch::nn::pad_sequence(&sequences, false, 0., rusttorch::nn::PaddingSide::Right)?;
    assert_eq!(
        Vec::<i64>::try_from(left.reshape([-1]))?,
        [-1, -1, 1, -1, 2, 3, 4, 5, 6]
    );
    assert_eq!(
        Vec::<i64>::try_from(right.reshape([-1]))?,
        [1, 2, 4, 0, 3, 5, 0, 0, 6]
    );
    let unpacked = rusttorch::nn::unpad_sequence(&right, &[1, 2, 3], false)?;
    let packed = rusttorch::nn::pack_sequence(&sequences, false)?;
    let restored = rusttorch::nn::unpack_sequence(&packed)?;
    assert_eq!(restored.len(), sequences.len());
    for (i, seq) in sequences.iter().enumerate() {
        assert!(seq.equal(&unpacked[i]));
        assert!(seq.equal(&restored[i]));
    }
    let order = Tensor::from_slice(&[1_i64, 2, 0]);
    let inverse = rusttorch::nn::invert_permutation(Some(&order))?.unwrap();
    assert_eq!(Vec::<i64>::try_from(inverse)?, [2, 0, 1]);
    assert!(rusttorch::nn::invert_permutation(None)?.is_none());
    assert!(rusttorch::nn::pack_sequence(&sequences, true).is_err());
    let empty = Tensor::zeros([0], (Kind::Int64, Device::Cpu));
    let mixed = [empty, Tensor::from_slice(&[7_i64])];
    let padded = rusttorch::nn::pad_sequence(&mixed, false, 0., rusttorch::nn::PaddingSide::Right)?;
    assert_eq!(padded.size(), [1, 2]);
    assert_eq!(
        rusttorch::nn::unpad_sequence(&padded, &[0, 1], false)?[0].size(),
        [0]
    );
    assert!(rusttorch::nn::pack_sequence(&mixed, false).is_err());
    for invalid in [
        vec![],
        vec![Tensor::new()],
        vec![Tensor::from(1_i64)],
        vec![Tensor::from_slice(&[1_i64]), Tensor::from_slice(&[1_f32])],
        vec![
            Tensor::ones([1, 2], (Kind::Int64, Device::Cpu)),
            Tensor::ones([2, 1], (Kind::Int64, Device::Cpu)),
        ],
    ] {
        assert!(
            rusttorch::nn::pad_sequence(&invalid, true, 0., rusttorch::nn::PaddingSide::Left)
                .is_err()
        );
    }
    for invalid in [
        Tensor::new(),
        Tensor::from_slice(&[0_i64, 0]),
        Tensor::from_slice(&[1_i64, -1]),
        Tensor::from_slice(&[0_f32]),
        order.unsqueeze(0),
    ] {
        assert!(rusttorch::nn::invert_permutation(Some(&invalid)).is_err());
    }
    assert!(rusttorch::nn::unpad_sequence(&right, &[3], false).is_err());
    assert!(rusttorch::nn::unpad_sequence(&right, &[4, 3, 2], false).is_err());
    Ok(())
}

#[test]
fn packed_sequence_conversions_keep_integer_metadata() -> Result<()> {
    let x = Tensor::arange(12, (Kind::Float, Device::Cpu))
        .view([2, 3, 2])
        .set_requires_grad(true);
    let batch = pack_padded_sequence(&x, &[1, 2], true, false)?;
    let other =
        rusttorch::nn::PackedSequence::to(&batch, rusttorch::DeviceSpec::Cpu, Kind::Double)?;
    assert_eq!(other.data().kind(), Kind::Double);
    assert!(!rusttorch::nn::PackedSequence::is_cuda(&other));
    assert!(!rusttorch::nn::PackedSequence::is_pinned(&other)?);
    assert_eq!(other.batch_sizes()?.device(), Device::Cpu);
    assert_eq!(other.batch_sizes()?.kind(), Kind::Int64);
    assert_eq!(other.sorted_indices()?.unwrap().kind(), Kind::Int64);
    assert_eq!(
        other.unsorted_indices()?.unwrap().device(),
        other.data().device()
    );
    assert_eq!(
        Vec::<i64>::try_from(other.unsorted_indices()?.unwrap())?,
        [1, 0]
    );
    assert_eq!(batch.data().kind(), Kind::Float);
    other.data().sum(Kind::Double).f_backward()?;
    assert_eq!(x.grad().sum(Kind::Float).double_value(&[]), 6.);
    assert!(
        batch
            .to(rusttorch::DeviceSpec::Cuda(usize::MAX), Kind::Float)
            .is_err()
    );
    Ok(())
}

#[derive(Deserialize)]
struct SequenceLists {
    lengths: Vec<i64>,
    inputs: Vec<Record>,
    left: Record,
    right: Record,
    prefixes: Vec<Record>,
    restored: Vec<Record>,
    packed: Record,
    is_cuda: bool,
    is_pinned: bool,
    inverse: Vec<i64>,
    grads: Vec<Record>,
}

fn check_sequence_lists(reference: SequenceLists) -> Result<()> {
    use rusttorch::nn::{
        PaddingSide, invert_permutation, pack_sequence, pad_sequence, unpack_sequence,
        unpad_sequence,
    };
    let items = reference
        .inputs
        .iter()
        .map(Record::input)
        .collect::<Vec<_>>();
    let left = pad_sequence(&items, true, -0.5, PaddingSide::Left)?;
    let right = pad_sequence(&items, false, 0.25, PaddingSide::Right)?;
    let prefixes = unpad_sequence(&right, &reference.lengths, false)?;
    reference.left.check(&left, "left padding");
    reference.right.check(&right, "right padding");
    let packed = pack_sequence(&items, false)?.to(rusttorch::DeviceSpec::Cpu, Kind::Double)?;
    let restored = unpack_sequence(&packed)?;
    assert_eq!(packed.data().kind(), Kind::Double);
    reference
        .packed
        .check(&packed.data().to_kind(Kind::Float), "packed values");
    assert_eq!(packed.is_cuda(), reference.is_cuda);
    assert_eq!(packed.is_pinned()?, reference.is_pinned);
    let inverse = invert_permutation(packed.sorted_indices()?.as_ref())?.unwrap();
    assert_eq!(Vec::<i64>::try_from(inverse)?, reference.inverse);
    assert_eq!(prefixes.len(), items.len());
    assert_eq!(restored.len(), items.len());
    let mut loss = left.square().sum(Kind::Float) + right.square().sum(Kind::Float);
    for (i, (prefix, sequence)) in prefixes.iter().zip(restored).enumerate() {
        reference.prefixes[i].check(prefix, "unpadded prefix");
        reference.restored[i].check(&sequence.to_kind(Kind::Float), "unpacked list");
        loss = loss + prefix.square().sum(Kind::Float) + sequence.square().sum(Kind::Double);
    }
    loss.f_backward()?;
    for (i, item) in items.iter().enumerate() {
        reference.grads[i].check(&item.grad(), "sequence list gradient");
    }
    Ok(())
}
