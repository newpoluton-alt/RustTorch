//! Explicit one-dimensional CPU tensor placements over an ordered group.
use super::{ProcessGroup, ReduceOp, invalid};
use crate::{Device, Kind, Result, Tensor, data::ResourceLimits};
use serde::Serialize;

/// Local interpretation of one global CPU tensor over the ranks of a group.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub enum Placement {
    /// Every peer holds the same full value.
    Replicate,
    /// Split one zero-based tensor axis into consecutive chunks.
    Shard(usize),
    /// Each peer contributes a full-shape summand.
    PartialSum,
}

/// Local length and starting offset for PyTorch's one-axis chunk convention.
/// Empty trailing shards start at the global axis size.
///
/// ```
/// use rusttorch::distributed::shard_size_and_offset;
/// assert_eq!(shard_size_and_offset(4, 3, 2)?, (0, 4));
/// # Ok::<(),rusttorch::RustTorchError>(())
/// ```
pub fn shard_size_and_offset(size: i64, world: usize, rank: usize) -> Result<(i64, i64)> {
    if size < 0 || !(1..=1024).contains(&world) || rank >= world {
        return Err(invalid("invalid axis size, world size or rank"));
    }
    let width = (size as u64).div_ceil(world as u64) as i64;
    let offset = width.saturating_mul(rank as i64).min(size);
    Ok((width.min(size - offset), offset))
}

fn checked_shape(input: &Tensor) -> Result<Vec<i64>> {
    if !input.defined()
        || input.device() != Device::Cpu
        || input.is_sparse()
        || input.is_mkldnn()
        || !matches!(input.f_kind()?, Kind::Float | Kind::Double | Kind::Int64)
    {
        return Err(invalid("expected dense CPU Float, Double or Int64"));
    }
    // Query metadata through a fallible call so nested inputs are rejected.
    let shape = Vec::<i64>::try_from(input.f_internal_shape_as_tensor()?)?;
    // The view kernel also rejects compressed sparse layouts.
    let _ = input.f_view_as(input)?;
    Ok(shape)
}

fn validate(shape: &[i64], placement: Placement, world: usize, rank: usize) -> Result<Vec<i64>> {
    shard_size_and_offset(0, world, rank)?;
    if shape.len() > 64
        || shape
            .iter()
            .any(|&n| !(0..=ResourceLimits::default().max_tensor_elements as i64).contains(&n))
    {
        return Err(invalid("invalid global dimensions"));
    }
    let dims: Vec<_> = shape.iter().map(|&n| n as usize).collect();
    ResourceLimits::default().tensor_elements(&dims)?;
    let mut local = shape.to_vec();
    if let Placement::Shard(axis) = placement {
        let n = local
            .get_mut(axis)
            .ok_or_else(|| invalid("invalid shard axis"))?;
        *n = shard_size_and_offset(*n, world, rank)?.0;
    }
    Ok(local)
}

/// A detached, rank-local CPU value with explicit placement and global shape.
///
/// Use all ranks in ascending rank order as one mesh. For replicas the caller
/// guarantees the same input everywhere. Shards may be empty. Every collective
/// participant must execute the same sequence of calls on the same group.
/// This API does not dispatch tensor operations automatically or propagate
/// gradients across communication. A full value must fit the default tensor
/// element limit and gathering must fit the group's message budget.
///
/// ```
/// use rusttorch::{Tensor, distributed::{DTensor, Placement}};
/// let x=Tensor::from_slice(&[0_i64,1,2,3,4]);
/// let last=DTensor::from_replicated(&x, Placement::Shard(0), 2, 3)?;
/// assert_eq!(Vec::<i64>::try_from(last.to_local()?)?,[4]);
/// assert_eq!(last.global_shape(),[5]);
/// # Ok::<(),rusttorch::RustTorchError>(())
/// ```
#[derive(Debug)]
pub struct DTensor {
    local: Tensor,
    shape: Vec<i64>,
    placement: Placement,
    rank: usize,
    world: usize,
}
impl DTensor {
    /// Copy an existing local contribution after validating its shape.
    pub fn from_local(
        local: &Tensor,
        shape: &[i64],
        placement: Placement,
        rank: usize,
        world: usize,
    ) -> Result<Self> {
        let expected = validate(shape, placement, world, rank)?;
        if checked_shape(local)? != expected {
            return Err(invalid("wrong local tensor shape"));
        }
        Ok(Self {
            local: local.f_detach()?.f_detach_copy()?,
            shape: shape.to_vec(),
            placement,
            rank,
            world,
        })
    }
    /// Take a private local shard or copy from a replicated full value.
    /// Use [`Self::from_local`] for partial sums.
    pub fn from_replicated(
        full: &Tensor,
        placement: Placement,
        rank: usize,
        world: usize,
    ) -> Result<Self> {
        let shape = checked_shape(full)?;
        validate(&shape, placement, world, rank)?;
        let local = match placement {
            Placement::Replicate => full.shallow_clone(),
            Placement::Shard(axis) => {
                let (len, start) = shard_size_and_offset(shape[axis], world, rank)?;
                full.f_narrow(axis as i64, start, len)?
            }
            Placement::PartialSum => return Err(invalid("cannot infer summands from replicas")),
        };
        Self::from_local(&local, &shape, placement, rank, world)
    }
    /// Shape of the tensor before distribution.
    pub fn global_shape(&self) -> &[i64] {
        &self.shape
    }
    /// Interpretation of this rank's local tensor.
    pub fn placement(&self) -> Placement {
        self.placement
    }
    /// Return a detached private copy of this rank's contribution.
    pub fn to_local(&self) -> Result<Tensor> {
        Ok(self.local.f_detach_copy()?)
    }
    /// Gather uneven shards or sum partials. Replicas need metadata exchange only.
    pub fn full_tensor(&self, group: &mut ProcessGroup) -> Result<Tensor> {
        self.materialize(group, Placement::Replicate)
    }
    /// Collectively switch to replicas or a different sharded axis. This
    /// implementation materializes the full value on every rank first.
    pub fn redistribute(&self, group: &mut ProcessGroup, target: Placement) -> Result<Self> {
        let full = self.materialize(group, target)?;
        Self::from_replicated(&full, target, self.rank, self.world)
    }
    fn materialize(&self, group: &mut ProcessGroup, target: Placement) -> Result<Tensor> {
        // Agree on both the input interpretation and requested operation
        // before selecting a collective. Include invalid ranks in the vote.
        let valid = self.rank == group.rank() && self.world == group.world_size();
        let metadata = serde_json::to_vec(&(
            "dtensor/v1",
            valid,
            &self.shape,
            self.placement,
            target,
            format!("{:?}", self.local.kind()),
        ))
        .map_err(|e| invalid(e.to_string()))?;
        let specs = group.all_gather_bytes(&metadata)?;
        if !valid || specs.iter().any(|s| s != &metadata) {
            return Err(invalid("DTensor rank, placement or metadata mismatch"));
        }
        validate(&self.shape, target, self.world, self.rank)?;
        if target == Placement::PartialSum {
            return Err(invalid("cannot redistribute to partial sums"));
        }
        match self.placement {
            Placement::Replicate => self.to_local(),
            Placement::PartialSum => group.all_reduce(&self.local, ReduceOp::Sum),
            Placement::Shard(axis) => {
                let n = self.shape[axis];
                let width = shard_size_and_offset(n, self.world, 0)?.0;
                let mut padded_shape = self.shape.clone();
                padded_shape[axis] = width;
                let padded = Tensor::f_zeros(&padded_shape, (self.local.kind(), Device::Cpu))?;
                padded
                    .f_narrow(axis as i64, 0, self.local.size()[axis])?
                    .f_copy_(&self.local)?;
                let chunks = group.all_gather(&padded)?;
                let parts = chunks
                    .iter()
                    .enumerate()
                    .map(|(r, t)| {
                        let len = shard_size_and_offset(n, self.world, r)?.0;
                        Ok(t.f_narrow(axis as i64, 0, len)?)
                    })
                    .collect::<Result<Vec<_>>>()?;
                Ok(Tensor::f_cat(&parts, axis as i64)?)
            }
        }
    }
}
