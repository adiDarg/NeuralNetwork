package NeuralNetwork.LossFunctions;

import org.ejml.data.DMatrixD1;

public interface LossFunction {
    double loss(DMatrixD1 prediction, DMatrixD1 expectedResult);
    DMatrixD1 gradient(DMatrixD1 prediction, DMatrixD1 expectedResult);
}
