package NeuralNetwork;


import NeuralNetwork.ActivationFunctions.ReLU;
import org.ejml.data.DMatrixD1;
import org.ejml.data.DMatrixRMaj;
import org.ejml.dense.row.CommonOps_DDRM;

import java.util.ArrayList;
import java.util.List;
import java.util.Random;

public class Main {
    public static void main(String[] args) throws Exception {
        Random random = new Random();
        int inputSize = 4;
        NeuralNetwork nn = new NeuralNetwork(List.of(1, 1), inputSize, new ReLU(), 0.05);
        int numBatches = 1000;
        int batchSize = 10;
        for (int i = 0; i < numBatches; i++) {
            List<Double> errors = new ArrayList<>(batchSize);
            for (int j = 0; j < batchSize; j++) {
                DMatrixRMaj input = new DMatrixRMaj(1, inputSize);
                for (int k = 0; k < inputSize; k++) {
                    input.set(0, k, random.nextInt(0, 2));
                }

                DMatrixD1 prediction = nn.predict(input);
                DMatrixD1 expectedResult = targetFunction(input);

                DMatrixD1 error = new DMatrixRMaj(1, prediction.numCols);
                CommonOps_DDRM.subtract(prediction, expectedResult, error);
                errors.add(CommonOps_DDRM.elementSum(error));
            }
            nn.learnBatch(batchSize, errors);
        }
        DMatrixRMaj input = new DMatrixRMaj(1, inputSize);
        for (int j = 0; j < inputSize; j++) {
            input.set(0, j, random.nextInt(0, 2));
        }
        System.out.println(input);
        System.out.println(nn.predict(input));
        //System.out.println(nn);
    }

    public static DMatrixD1 targetFunction(DMatrixD1 input) {
        double average = CommonOps_DDRM.elementSum(input) / input.numCols;
        DMatrixD1 output = new DMatrixRMaj(1, 1);
        output.set(0, 0, average);
        return output;
    }
}
