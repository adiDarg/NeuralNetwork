package NeuralNetwork;


import NeuralNetwork.ActivationFunctions.ReLU;
import NeuralNetwork.WeightInitialization.KaimingHe.KaimingHeInitialization;
import NeuralNetwork.WeightInitialization.WeightInitializationMethod;
import org.ejml.data.DMatrixD1;
import org.ejml.data.DMatrixRMaj;
import org.ejml.dense.row.CommonOps_DDRM;

import java.util.ArrayList;
import java.util.List;
import java.util.Random;

public class Main {
    public static void main(String[] args) throws Exception {
        int numBatches = 1000;
        int batchSize = 10;
        int inputSize = 10;
        List<Integer> layerSizes = List.of(1, 10, 1);
        int numTests = 100;
        double totalError = 0;
        for (int i = 0; i < numTests; i++){
            totalError += Math.abs(getNetworkError(layerSizes, numBatches, batchSize, inputSize));
            if (Double.isNaN(totalError)){
                return;
            }
        }
        System.out.println(totalError / numTests);
    }
    public static double getNetworkError(List<Integer> layerSizes, int numBatches, int batchSize, int inputSize) throws Exception {
        Random random = new Random();
        WeightInitializationMethod weightInitMethod = new KaimingHeInitialization(inputSize, true);
        NeuralNetwork nn = new NeuralNetwork(layerSizes, inputSize, new ReLU(), 0.05, weightInitMethod);
        for (int i = 0; i < numBatches; i++) {
            List<Double> errors = new ArrayList<>(batchSize);
            for (int j = 0; j < batchSize; j++) {
                DMatrixRMaj input = new DMatrixRMaj(1, inputSize);
                for (int k = 0; k < inputSize; k++) {
                    input.set(0, k, random.nextInt(0, 2));
                }

                double prediction = nn.predict(input).get(0, 0);
                double expectedResult = targetFunction(input);

                DMatrixD1 error = new DMatrixRMaj(1, 1);
                error.set(0,0, prediction - expectedResult);
                errors.add(CommonOps_DDRM.elementSum(error));
            }
            nn.learnBatch(batchSize, errors);
        }
        int numTests = 1000;
        double totalError = 0;
        for (int i = 0; i < numTests; i++) {
            DMatrixRMaj input = new DMatrixRMaj(1, inputSize);
            for (int k = 0; k < inputSize; k++) {
                input.set(0, k, random.nextInt(0, 2));
            }

            double prediction = nn.predict(input).get(0, 0);
            double expectedResult = targetFunction(input);

            totalError += prediction - expectedResult;
        }
        return totalError / numTests;
    }

    public static double targetFunction(DMatrixD1 input) {
        return CommonOps_DDRM.elementSum(input) / input.numCols;
    }
}
