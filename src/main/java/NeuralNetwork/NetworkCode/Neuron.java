package NeuralNetwork.NetworkCode;

import NeuralNetwork.ActivationFunctions.ActivationFunction;
import org.ejml.data.DMatrixD1;
import org.ejml.data.DMatrixRMaj;
import org.ejml.dense.row.misc.TransposeAlgs_DDRM;
import org.ejml.dense.row.mult.MatrixVectorMult_DDRM;

import java.util.ArrayList;
import java.util.List;


public class Neuron {
    private final DMatrixD1 weights;
    private double bias;
    private final ActivationFunction activationFunction;
    private final double learnRate;
    private final List<DMatrixD1> inputs;
    private final List<Double> rawOutputs;

    public Neuron(DMatrixRMaj weights, double bias,
                  ActivationFunction activationFunction, double learnRate) throws Exception {
        if (weights.numRows != 1){
            throw new Exception("Weights must be given with dimensions: (numRows = 1, numCols = d)");
        }
        else {
            this.weights = new DMatrixRMaj(weights.numCols, 1);
            TransposeAlgs_DDRM.standard(weights, (DMatrixRMaj) this.weights);
        }
        this.bias = bias;
        this.activationFunction = activationFunction;
        this.learnRate = learnRate;
        this.inputs = new ArrayList<>();
        this.rawOutputs = new ArrayList<>();
    }

    public double activate(DMatrixD1 input) {
        // Returns activated output, Saves raw output
        if (input.numRows != weights.numCols || input.numCols != weights.numRows){
            return 0;
        }
        DMatrixRMaj temp = new DMatrixRMaj(1, 1);
        MatrixVectorMult_DDRM.mult((DMatrixRMaj) input, weights, temp);
        double rawOutput = temp.get(0,0) + bias;
        double activatedOutput = activationFunction.apply(rawOutput);

        inputs.add(input);
        rawOutputs.add(rawOutput);

        return activatedOutput;
    }

    public List<DMatrixD1> learnBatch(int n, List<Double> errors) {
        // Expects errors = list of losses for output layer
        // List[i] = vector of errors from neuron (i)
        // (List[i])[j] = error from batch (j) of neuron (i)
        List<DMatrixD1> function_outputs = new ArrayList<>(n);
        for (int i = 0; i < n; i++){
            double rawPrediction = rawOutputs.get(i);
            double error = ((double) 2/n) * errors.get(i) * activationFunction.applyDerivative(rawPrediction);
            bias -= learnRate * error;

            DMatrixD1 input = inputs.get(i);
            DMatrixD1 function_output = new DMatrixRMaj(1, weights.numRows);
            for (int j = 0; j < weights.numRows; j++){
                function_output.set(0, j, error * weights.get(j, 0));
                weights.set(j, 0, weights.get(j,0) - learnRate * error * input.get(0, j));
            }
            function_outputs.add(function_output);
        }
        clearInputs();
        // Error of the previous layer - List size (n), Vector size = previous layer size/current neuron input size
        return function_outputs;
    }

    public String toString(){
        return "Weights: " + weights.toString() + "\nBias: " + bias;
    }

    public void clearInputs(){
        inputs.clear();
    }

    public DMatrixD1 getWeights(){
        return this.weights;
    }
}
