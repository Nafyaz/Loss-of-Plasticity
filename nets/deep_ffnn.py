from collections.abc import Callable

import equinox as eqx
import jax


class Layer(eqx.Module):
    weight: jax.Array
    bias: jax.Array
    act_layer: Callable | None

    def __init__(
        self,
        in_shape: int,
        out_shape: int,
        act_type: str = "relu",
        key: int = 42,
    ):
        key = jax.random.PRNGKey(key)
        wkey, bkey = jax.random.split(key)

        initializer = jax.nn.initializers.he_uniform()

        self.weight = initializer(wkey, (in_shape, out_shape))
        self.bias = initializer(bkey, (out_shape,))

        if act_type == "linear":
            self.act_layer = None
        elif act_type == "relu":
            self.act_layer = jax.nn.relu
        elif act_type == "sigmoid":
            self.act_layer = jax.nn.sigmoid
        else:
            raise ValueError(f"Unknown activation type: {act_type}")

    def __call__(self, x):
        x = x @ self.weight + self.bias
        if self.act_layer is not None:
            x = self.act_layer(x)
        return x


class DeepFFNN(eqx.Module):
    in_layer: Layer
    hidden_layers: list[Layer]
    out_layer: Layer

    def __init__(
        self,
        input_size: int,
        num_hidden_layers: int = 2,
        num_features: int = 2000,
        num_outputs: int = 1,
        act_type: str = "relu",
    ):
        self.in_layer = Layer(input_size, num_features, act_type)

        self.hidden_layers = [
            Layer(num_features, num_features, act_type)
            for _ in range(num_hidden_layers)
        ]

        self.out_layer = Layer(num_features, num_outputs, act_type="linear")

    def __call__(self, x):
        x = self.in_layer(x)
        for hidden_layer in self.hidden_layers:
            x = hidden_layer(x)
        return self.out_layer(x)
