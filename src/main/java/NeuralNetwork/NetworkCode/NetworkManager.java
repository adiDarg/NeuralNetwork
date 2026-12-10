package NeuralNetwork.NetworkCode;

import org.ejml.data.DMatrixD1;
import org.ejml.data.DMatrixRMaj;
import org.ejml.dense.row.CommonOps_DDRM;

import java.util.ArrayList;
import java.util.List;

public class NetworkManager {
    private final NeuralNetwork neuralNetwork;
    private final int batchSize;
    public NetworkManager(NeuralNetwork neuralNetwork, int batchSize) {
        this.neuralNetwork = neuralNetwork;
        this.batchSize = batchSize;
    }
    public void train(List<DMatrixD1> inputs, List<DMatrixD1> outputs) throws Exception {
        if (inputs.size() != outputs.size()) {
            throw new Exception("Size of input and output samples don't match");
        }
        List<DMatrixD1> errors = new ArrayList<>(batchSize);
        for (int i = 0; i < inputs.size(); i++) {
            DMatrixD1 prediction = neuralNetwork.predict(inputs.get(i));
            DMatrixD1 error = new DMatrixRMaj(1, prediction.numCols);
            CommonOps_DDRM.subtract(prediction, outputs.get(i), error);
            errors.add(error);

            if (i != 0 && i % batchSize == 0) {
                System.out.println("Learning batch " + i/batchSize);
                neuralNetwork.learnBatch(batchSize, errors);
                errors.clear();
            }
            else if (i == inputs.size() - 1) {
                neuralNetwork.learnBatch(i % batchSize, errors);
                errors.clear();
            }
        }
    }
    public DMatrixD1 test(List<DMatrixD1> inputs, List<DMatrixD1> outputs) throws Exception {
        if (inputs.size() != outputs.size()) {
            throw new Exception("Size of input and output samples don't match");
        }
        DMatrixD1 cumulativeError = new DMatrixRMaj(1, outputs.get(0).getNumCols());
        for (int i = 0; i < inputs.size(); i++) {
            DMatrixD1 prediction = neuralNetwork.predict(inputs.get(i));
            DMatrixD1 error = new DMatrixRMaj(1, prediction.numCols);
            CommonOps_DDRM.subtract(prediction, outputs.get(i), error);
            CommonOps_DDRM.elementMult(error, error, error);
            CommonOps_DDRM.add(cumulativeError, error, cumulativeError);
        }
        CommonOps_DDRM.divide(cumulativeError, inputs.size());
        return cumulativeError;
    }
}
