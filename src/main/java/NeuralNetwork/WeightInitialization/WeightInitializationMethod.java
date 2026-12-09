package NeuralNetwork.WeightInitialization;

import NeuralNetwork.Neuron;

import java.util.List;

public interface WeightInitializationMethod {
    void initialize(List<List<Neuron>> neurons);
}
