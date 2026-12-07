package NeuralNetwork;


import NeuralNetwork.ActivationFunctions.ReLU;
import org.ejml.data.DMatrixD1;
import org.ejml.data.DMatrixRMaj;

import java.util.Random;

public class Main {
    public static void main(String[] args) throws Exception {

        DMatrixRMaj initWeights = new DMatrixRMaj(1, 2);
        double initBias = 0;
        double learnRate = 0.05;
        Neuron neuron = new Neuron(initWeights, initBias, new ReLU(), learnRate);

        Random random = new Random();

        int batches = 4000;

        for (int j = 0; j < batches; j++) {
            int n = 50;
            DMatrixRMaj[] inputs = new DMatrixRMaj[n];
            double[] zValues = new double[n];
            double[] predictions = new double[n];
            double[] expectedResults = new double[n];

            for (int i = 0; i < n; i++) {
                double input1 = random.nextInt(0,2);
                double input2 = random.nextInt(0,2);
                double[][] inputData = new double[][]{{input1, input2}};
                DMatrixRMaj input = new DMatrixRMaj(inputData);

                double expectedOutput = targetFunction(input1, input2)? 1 : 0;
                DMatrixD1 result = neuron.activate(input);

                inputs[i] = input;
                zValues[i] = result.get(0, 0);
                predictions[i] = result.get(0, 1);
                expectedResults[i] = expectedOutput;
            }
            neuron.learn(inputs, zValues, predictions, expectedResults, n);
        }

        int tests = 10000;
        int pass = 0;
        for (int i = 0; i < tests; i++) {
            double input1 = random.nextInt(0,2);
            double input2 = random.nextInt(0,2);
            double[][] inputData = new double[][]{{input1, input2}};
            DMatrixRMaj input = new DMatrixRMaj(inputData);

            double expectedOutput = targetFunction(input1, input2)? 1 : 0;
            DMatrixD1 result = neuron.activate(input);
            double comp = result.get(0,1) >= 0.5? 1:0;
            pass += comp == expectedOutput? 1:0;
        }
        System.out.println(neuron);
        System.out.println(pass + "/" + tests);
    }

    public static boolean targetFunction(double input1, double input2) {
        return input1 * input2 > 0;
    }
}
