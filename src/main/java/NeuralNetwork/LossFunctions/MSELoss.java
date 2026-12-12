package NeuralNetwork.LossFunctions;

import org.ejml.data.DMatrixD1;
import org.ejml.data.DMatrixRMaj;
import org.ejml.dense.row.CommonOps_DDRM;

public class MSELoss implements LossFunction {
    @Override
    public double loss(DMatrixD1 prediction, DMatrixD1 expectedResult) {
        DMatrixD1 error = new DMatrixRMaj(prediction.numRows, prediction.numCols);
        CommonOps_DDRM.subtract(prediction, expectedResult, error);
        CommonOps_DDRM.elementMult(error, error);
        return CommonOps_DDRM.elementSum(error) / error.getNumElements();
    }

    @Override
    public DMatrixD1 gradient(DMatrixD1 prediction, DMatrixD1 expectedResult) {
        DMatrixD1 gradient = new DMatrixRMaj(prediction.numRows, prediction.numCols);
        CommonOps_DDRM.subtract(prediction, expectedResult, gradient);
        CommonOps_DDRM.scale(2.0 / gradient.getNumElements(), gradient);
        return gradient;
    }
}
