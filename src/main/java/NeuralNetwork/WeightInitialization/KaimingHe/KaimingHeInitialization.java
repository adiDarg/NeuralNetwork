package NeuralNetwork.WeightInitialization.KaimingHe;

import NeuralNetwork.NetworkCode.Neuron;
import NeuralNetwork.WeightInitialization.WeightInitializationMethod;
import org.ejml.data.DMatrixD1;

import java.util.List;
import java.util.Random;

public class KaimingHeInitialization implements WeightInitializationMethod {
    private final int inputSize;
    private final boolean isFanInMode;
    public KaimingHeInitialization(int inputSize, boolean isFanInMode) {
        this.inputSize = inputSize;
        this.isFanInMode = isFanInMode;
    }
    @Override
    public void initialize(List<List<Neuron>> neurons) {
        Random rand = new Random();
        for (int i = 0; i < neurons.size(); i++) {
            List<Neuron> layer = neurons.get(i);
            double n = this.isFanInMode? (i == 0? this.inputSize: neurons.get(i - 1).size()) :
                    (i == neurons.size()-1? neurons.get(i).size() : neurons.get(i+1).size());
            double bound = Math.sqrt(6/n);
            for (Neuron neuron : layer) {
                DMatrixD1 weights = neuron.getWeights();
                for (int k = 0; k < weights.numRows; k++) {
                    weights.set(k, 0, rand.nextDouble(-bound, bound));
                }
            }
        }
    }
}
