package NeuralNetwork.LossFunctions;

import org.ejml.data.DMatrixD1;
import org.ejml.data.DMatrixRMaj;
import org.ejml.dense.row.CommonOps_DDRM;

public class CrossEntropyLoss implements LossFunction{
    @Override
    public double loss(DMatrixD1 prediction, DMatrixD1 expectedResult) {
        DMatrixD1 loss = new DMatrixRMaj(1, prediction.numCols);
        for (int i = 0; i < prediction.numCols; i++){
            double p = Math.max(prediction.get(0, i), 1e-15);
            loss.set(0, i, -1 * expectedResult.get(0, i) * Math.log(p));
        }
        return CommonOps_DDRM.elementSum(loss) / loss.numCols;
    }

    @Override
    public DMatrixD1 gradient(DMatrixD1 prediction, DMatrixD1 expectedResult) {
        DMatrixD1 gradient = new DMatrixRMaj(1, prediction.numCols);
        for (int i = 0; i < prediction.numCols; i++){
            gradient.set(0, i, prediction.get(0, i) - expectedResult.get(0, i));
        }
        return gradient;
    }
}
