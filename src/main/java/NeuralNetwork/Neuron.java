package NeuralNetwork;

import NeuralNetwork.ActivationFunctions.ActivationFunction;
import org.ejml.data.DMatrixD1;
import org.ejml.data.DMatrixRMaj;
import org.ejml.dense.row.misc.TransposeAlgs_DDRM;
import org.ejml.dense.row.mult.MatrixVectorMult_DDRM;


public class Neuron {
    private final DMatrixRMaj weights;
    private double bias;
    private final ActivationFunction activationFunction;
    private final double learnRate;

    public Neuron(DMatrixRMaj weights, double bias,
                  ActivationFunction activationFunction, double learnRate) throws Exception {
        if (weights.numRows != 1){
            throw new Exception("Weights must be given with dimensions: (numRows = 1, numCols = d)");
        }
        else {
            this.weights = new DMatrixRMaj(weights.numCols, 1);
            TransposeAlgs_DDRM.standard(weights, this.weights);
        }
        this.bias = bias;
        this.activationFunction = activationFunction;
        this.learnRate = learnRate;
    }

    public DMatrixD1 activate(DMatrixRMaj input) {
        // Returns raw output and activated output
        if (input.numRows != weights.numCols || input.numCols != weights.numRows){
            return null;
        }
        DMatrixD1 output = new DMatrixRMaj(1, 2);
        DMatrixRMaj temp = new DMatrixRMaj(1, 1);
        MatrixVectorMult_DDRM.mult(input, weights, temp);
        output.set(0, 0, temp.get(0,0) + bias);
        output.set(0, 1, activationFunction.apply(output.get(0,0)));
        return output;
    }
    public void learn(DMatrixRMaj input, double z, double prediction, double expectedResult) {
        double error = 2 * (prediction - expectedResult);
        double z_der = activationFunction.applyDerivative(z);
        bias = bias - learnRate * error * z_der;
        for (int i = 0; i < weights.numRows; i++){
            weights.set(i, 0, weights.get(i,0) - learnRate * error * z_der * input.get(0, i));
        }
    }

    public void learn(DMatrixRMaj[] inputs, double[] zValues, double[] predictions, double[] expectedResults, int n) {
        DMatrixRMaj learnWeights = new DMatrixRMaj(weights.numRows, weights.numCols);
        double learnBias = 0;
        for (int i = 0; i < n; i++){
            double biasSum = (predictions[i] - expectedResults[i]) * activationFunction.applyDerivative(zValues[i]);
            learnBias += biasSum;
            for (int j = 0; j < weights.numRows; j++){
                learnWeights.set(j, 0, learnWeights.get(j,0) + learnBias * inputs[i].get(0, j));
            }
        }
        bias = bias - learnRate * ((double) 2 /n) * learnBias;
        for (int i = 0; i < weights.numRows; i++){
            weights.set(i, 0, weights.get(i,0) - learnRate * ((double) 2 /n) * learnWeights.get(i,0));
        }
    }

    public String toString(){
        return "Weights: " + weights.toString() + "\nBias: " + bias;
    }
}
