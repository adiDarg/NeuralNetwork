package NeuralNetwork.LossFunctions;

import org.ejml.data.DMatrixD1;
import org.ejml.data.DMatrixRMaj;
import org.ejml.dense.row.CommonOps_DDRM;

public class SoftmaxCrossEntropyLoss extends CrossEntropyLoss {
    @Override
    public double loss(DMatrixD1 prediction, DMatrixD1 expectedResult) {
        DMatrixD1 softMaxedPrediction = softmax(prediction);
        return super.loss(softMaxedPrediction, expectedResult);
    }

    @Override
    public DMatrixD1 gradient(DMatrixD1 prediction, DMatrixD1 expectedResult) {
        DMatrixD1 grad = softmax(prediction);
        CommonOps_DDRM.subtractEquals(grad, expectedResult);
        return grad;
    }

    public DMatrixD1 softmax(DMatrixD1 prediction) {
        DMatrixD1 result = new DMatrixRMaj(1, prediction.numCols);
        double max = CommonOps_DDRM.elementMax(prediction);
        double expSum = 0.0;
        for (int i = 0; i < prediction.numCols; i++) {
            double exp = Math.exp(prediction.get(0, i) - max);
            result.set(0, i, exp);
            expSum += exp;
        }
        CommonOps_DDRM.divide(result, expSum);
        return result;
    }
}
