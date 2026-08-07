from nets.deep_ffnn import DeepFFNN


def permuted_mnist():
    net = DeepFFNN(
        input_size=784,
        num_hidden_layers=3,
        num_features=2000,
        num_outputs=10,
        act_type="relu",
    )

    # learner = Backprop(net = net, step_size=)
