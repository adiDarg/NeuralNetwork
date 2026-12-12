package NeuralNetwork.NetworkCode;

import NeuralNetwork.LossFunctions.LossFunction;
import org.ejml.data.DMatrixD1;

import java.util.ArrayList;
import java.util.List;

public class NetworkManager {
    private final NeuralNetwork neuralNetwork;
    private final int batchSize;
    private final LossFunction lossFunction;
    public NetworkManager(NeuralNetwork neuralNetwork, int batchSize, LossFunction lossFunction) {
        this.neuralNetwork = neuralNetwork;
        this.batchSize = batchSize;
        this.lossFunction = lossFunction;
    }
    public void train(List<DMatrixD1> inputs, List<DMatrixD1> outputs) throws Exception {
        if (inputs.size() != outputs.size()) {
            throw new Exception("Size of input and output samples don't match");
        }
        List<DMatrixD1> gradients = new ArrayList<>(batchSize);
        for (int i = 0; i < inputs.size(); i++) {
            DMatrixD1 prediction = neuralNetwork.predict(inputs.get(i));
            DMatrixD1 gradient = lossFunction.gradient(prediction, outputs.get(i));
            gradients.add(gradient);

            if (i != 0 && i % batchSize == 0) {
                neuralNetwork.learnBatch(gradients);
                gradients.clear();
            }
            else if (i == inputs.size() - 1) {
                neuralNetwork.learnBatch(gradients);
                gradients.clear();
            }
        }
    }
    public double test(List<DMatrixD1> inputs, List<DMatrixD1> outputs) throws Exception {
        if (inputs.size() != outputs.size()) {
            throw new Exception("Size of input and output samples don't match");
        }
        double accuracy = 0;
        for (int i = 0; i < inputs.size(); i++) {
            DMatrixD1 prediction = neuralNetwork.predict(inputs.get(i));
            int predictedClass = argmax(prediction);
            int actualClass = argmax(outputs.get(i));
            boolean isCorrect = (predictedClass == actualClass);
            accuracy += isCorrect? 1 : 0;
        }
        return accuracy / inputs.size();
    }
    private static int argmax(DMatrixD1 vector) {
        int bestIdx = 0;
        double bestVal = vector.get(0, 0);
        for (int i = 1; i < vector.getNumElements(); i++) {
            double val = vector.get(0, i);
            if (val > bestVal) {
                bestVal = val;
                bestIdx = i;
            }
        }
        return bestIdx;
    }
}
