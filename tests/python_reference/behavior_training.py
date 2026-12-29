"""Device-specific reference observations for tests/behavior_training.rs."""

import torch
from torch.nn import functional as F


def leaf(device, data):
    return torch.tensor(data, device=device, dtype=torch.float32, requires_grad=True)


def observe(metadata=None, **tensors):
    first = next(iter(tensors.values()))
    for tensor in tensors.values():
        assert tensor.device == first.device
        assert tensor.dtype == torch.float32 and tensor.layout == torch.strided
    return {
        "device": first.device.type,
        "dtype": str(first.dtype).removeprefix("torch."),
        "layout": str(first.layout).removeprefix("torch."),
        "metadata": {
            **(metadata or {}),
            "shapes": {k: list(v.shape) for k, v in tensors.items()},
            "strides": {k: list(v.stride()) for k, v in tensors.items()},
        },
        "values": {k: v.detach().flatten().cpu().tolist() for k, v in tensors.items()},
    }


def test_gather_class_scores(device):
    x = leaf(device, [1, -2, 3, 4, 5, 6])
    labels = torch.tensor([[1], [0]], device=device)
    selected = torch.gather(x.reshape(2, 3), 1, labels).squeeze(1)
    selected.square().sum().backward()
    return observe(scores=selected, gradient=x.grad)


def test_repeated_group_sum(device):
    x = leaf(device, [-2, 1, 3, 2, 1, 5])
    ids = torch.tensor([2, 0, 2], device=device)
    totals = torch.index_add(x.new_zeros(3, 2), 0, ids, x.reshape(3, 2))
    totals.square().sum().backward()
    return observe(totals=totals, gradient=x.grad)


def test_replace_masked_values(device):
    x = leaf(device, [1, -2, 0, -3])
    replacements = leaf(device, [4, 5, 6, 7])
    output = torch.where(x < 0, replacements, x)
    output.sum().backward()
    return observe(output=output, input_gradient=x.grad, replacement_gradient=replacements.grad)


def test_gradient_scope_inside_inference(device):
    x = leaf(device, [-1, 0, 3])
    with torch.no_grad():
        before = x.square()
        with torch.enable_grad():
            recorded = x.square()
        after = x.square()
    flags = [v.requires_grad for v in (before, recorded, after, x.square())]
    recorded.sum().backward()
    return observe({"recording": flags}, output=recorded, gradient=x.grad)


def test_strided_projection(device):
    layer = torch.nn.Linear(3, 2, bias=False, device=device, dtype=torch.float32)
    weights = layer.weight.new_tensor([[1, -1, 0], [2, 1, -2]])
    with torch.no_grad():
        layer.weight.copy_(weights)
    x = weights.new_tensor([[1, 2], [3, 4], [5, 6]]).t().requires_grad_()
    output = layer(x)
    torch.testing.assert_close(output, F.linear(x, weights))
    output.square().sum().backward()
    return observe({"input_stride": list(x.stride())}, output=output, input_gradient=x.grad,
                   weight_gradient=layer.weight.grad)


def test_relu_zero_boundary(device):
    x = leaf(device, [-1, 0, 2, 4])
    output = torch.nn.ReLU()(x)
    torch.testing.assert_close(output, F.relu(x))
    output.sum().backward()
    return observe(output=output, gradient=x.grad)


def test_flatten_transposed_features(device):
    x = leaf(device, [1, 2, 3, 4, 5, 6, 7, 8])
    unchanged = torch.nn.Identity()(x.reshape(2, 2, 2).transpose(1, 2))
    output = torch.nn.Flatten()(unchanged)
    torch.testing.assert_close(output, torch.flatten(unchanged, 1, -1))
    output.square().sum().backward()
    return observe({"input_stride": list(unchanged.stride())}, output=output, gradient=x.grad)


def test_gelu_approximation_gradients(device):
    x = leaf(device, [-3, -0.5, 0, 0.5, 3])
    other = x.detach().requires_grad_()
    exact = F.gelu(x)
    tanh = F.gelu(other, approximate="tanh")
    torch.testing.assert_close(tanh, torch.nn.GELU(approximate="tanh")(other))
    exact.sum().backward()
    tanh.sum().backward()
    return observe(exact=exact, tanh=tanh, exact_gradient=x.grad, tanh_gradient=other.grad)


def test_dropout_training_and_inference(device):
    x = leaf(device, [1, -2, 3])
    layer = torch.nn.Dropout(p=1.0)
    training = layer.train()(x)
    evaluation = layer.eval()(x)
    torch.testing.assert_close(training, F.dropout(x, p=1.0, training=True))
    (training + evaluation).sum().backward()
    return observe(training=training, evaluation=evaluation, gradient=x.grad)


def test_rejects_dropout_above_one(device):
    x = leaf(device, [1, -2])
    try:
        F.dropout(x, p=1.25, training=True)
    except ValueError as error:
        if "probability" not in str(error):
            raise
    else:
        raise AssertionError("dropout accepted probability above one")
    assert x.grad is None
    return observe({"error": "probability_range"}, input=x)


def test_mean_squared_error(device):
    predictions = leaf(device, [-1, 0, 2, 3])
    labels = leaf(device, [0, -1, 0, 2])
    loss = F.mse_loss(predictions, labels)
    loss.backward()
    return observe(loss=loss, prediction_gradient=predictions.grad, label_gradient=labels.grad)


def test_weighted_cross_entropy(device):
    x = leaf(device, [2, 0, -1, -1, 3, 1, 2, 0, 3])
    labels = torch.tensor([0, -100, 2], device=device)
    loss = F.cross_entropy(x.reshape(3, 3), labels, weight=x.new_tensor([1, 2, 3]),
                           label_smoothing=0.125)
    loss.backward()
    return observe(loss=loss, gradient=x.grad)


def test_binary_logits_with_positive_weights(device):
    x = leaf(device, [-4, 1, 2, -2])
    labels = x.new_tensor([[0, 1], [1, 0]])
    loss = F.binary_cross_entropy_with_logits(x.reshape(2, 2), labels,
                                               pos_weight=x.new_tensor([1, 3]), reduction="none")
    loss.sum().backward()
    return observe(loss=loss, gradient=x.grad)


def test_normal_broadcast_scores(device):
    mean = leaf(device, [0.25, -0.5])
    scale = leaf(device, [0.75])
    distribution = torch.distributions.Normal(mean, scale)
    scores = distribution.log_prob(mean.new_tensor([[0.5], [-1.0]]))
    entropy = distribution.entropy()
    (scores + entropy).sum().backward()
    return observe(scores=scores, entropy=entropy, mean=distribution.mean,
                   variance=distribution.variance, mean_gradient=mean.grad, scale_gradient=scale.grad)


def test_rejects_nonpositive_normal_scale(device):
    mean = leaf(device, [-1, 1])
    scale = leaf(device, [1, 0])
    try:
        torch.distributions.Normal(mean, scale, validate_args=True)
    except ValueError as error:
        if "scale" not in str(error):
            raise
    else:
        raise AssertionError("Normal accepted a zero scale")
    assert mean.grad is None and scale.grad is None
    return observe({"error": "nonpositive_scale"}, mean=mean, scale=scale)


def test_bernoulli_broadcast_scores(device):
    x = leaf(device, [-2, 1, 0, 3])
    events = torch.distributions.Bernoulli(logits=x.reshape(2, 2))
    scores = events.log_prob(x.new_tensor([1, 0]))
    entropy = events.entropy()
    (scores + entropy).sum().backward()
    return observe(scores=scores, entropy=entropy, probabilities=events.probs, gradient=x.grad)


def test_categorical_broadcast_scores(device):
    x = leaf(device, [1, 2, -1, -1, 0, 2])
    choices = torch.distributions.Categorical(logits=x.reshape(2, 3))
    scores = choices.log_prob(torch.tensor([[2], [0]], device=device))
    entropy = choices.entropy()
    (scores + entropy).sum().backward()
    return observe(scores=scores, entropy=entropy, probabilities=choices.probs, gradient=x.grad)
