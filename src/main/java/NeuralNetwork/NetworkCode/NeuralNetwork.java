package NeuralNetwork.NetworkCode;

import NeuralNetwork.ActivationFunctions.ActivationFunction;
import NeuralNetwork.WeightInitialization.WeightInitializationMethod;
import org.ejml.data.DMatrixD1;
import org.ejml.data.DMatrixRMaj;

import java.util.ArrayList;
import java.util.LinkedList;
import java.util.List;

public class NeuralNetwork {
    private final List<List<Neuron>> neurons;
    private final int inputSize;
    public NeuralNetwork(List<Integer> layerSizes, int inputSize,
                         ActivationFunction activationFunction, double learnRate,
                         WeightInitializationMethod weightInitializationMethod) throws Exception {
        this.inputSize = inputSize;
        neurons = new ArrayList<>();
        for(int i=0; i<layerSizes.size(); i++){
            List<Neuron> layer = new LinkedList<>();
            for (int j=0; j<layerSizes.get(i); j++){
                DMatrixRMaj weights = new DMatrixRMaj(1, i == 0? inputSize: layerSizes.get(i-1));
                layer.add(new Neuron(weights, 0.0, activationFunction,learnRate));
            }
            neurons.add(layer);
        }
        weightInitializationMethod.initialize(neurons);
    }

    public DMatrixD1 predict(DMatrixD1 input) throws Exception {
        if (input.numCols != inputSize){
            throw new Exception("Input is of the wrong input size");
        }
        for (List<Neuron> layer : neurons) {
            DMatrixRMaj currentOutput = new DMatrixRMaj(1, layer.size());
            for (int j = 0; j < layer.size(); j++) {
                currentOutput.set(0, j, layer.get(j).activate(input));
            }
            input = currentOutput;
        }
        return input;
    }

    public void learnBatch(int n, List<DMatrixD1> errors){
        List<List<Double>> errorsByNeuron = new LinkedList<>();
        for (int i = 0; i < neurons.get(neurons.size() - 1).size(); i++){
            for (int j = 0; j < n; j++){
                if (errorsByNeuron.size() <= i){
                    errorsByNeuron.add(new LinkedList<>());
                }
                errorsByNeuron.get(i).add(errors.get(j).get(0, i));
            }
        }
        for (int i = neurons.size() - 1; i >= 0; i--) {
            List<List<Double>> newErrorsByNeuron = new LinkedList<>();
            List<Neuron> layer = neurons.get(i);
            for (int j = 0; j < layer.size(); j++){
                Neuron neuron = layer.get(j);

                // Update errors data structure for layer (i-1)
                // Get errors for every neuron in layer (i-1), in sorted list by index in batch
                List<DMatrixD1> batchErrors = neuron.learnBatch(n, errorsByNeuron.get(j));
                for (int k = 0; k < batchErrors.size(); k++) {
                    DMatrixD1 errorsBatchK = batchErrors.get(k);
                    // For a vector belonging to index (K) of batch, add each error to the corresponding list
                    for (int l = 0; l < errorsBatchK.numCols; l++) {
                        if (newErrorsByNeuron.size() <= l) {
                            newErrorsByNeuron.add(new LinkedList<>());
                        }
                        // Get list of errors for neuron at index (L)
                        List<Double> listOfNeuronL = newErrorsByNeuron.get(l);
                        if (listOfNeuronL.size() <= k){
                            listOfNeuronL.add(0.0);
                        }
                        // Add error (k) to the cumulative error of the batch for neuron (l)
                        listOfNeuronL.set(k, listOfNeuronL.get(k) + errorsBatchK.get(l));
                    }
                }
            }
            errorsByNeuron = newErrorsByNeuron;
        }
    }
    public String toString(){
        StringBuilder output = new StringBuilder();
        for (int i = 0; i < neurons.size(); i++){
            List<Neuron> layer = neurons.get(i);
            output.append("Layer ").append(i).append(":\n");
            for (int j = 0; j < layer.size(); j++){
                output.append("Neuron ").append(j).append(":\n");
                output.append(layer.get(j)).append("\n");
            }
        }
        return output.toString();
    }
}
