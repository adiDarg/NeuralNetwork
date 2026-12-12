package NeuralNetwork.MNISTDataset;

import org.ejml.data.DMatrixD1;
import org.ejml.data.DMatrixRMaj;

import java.util.ArrayList;
import java.util.List;

public class TrainingDataGenerator {

    public static List<DMatrixD1> convertImagesToInputs(byte[][][] images) {
        List<DMatrixD1> inputs = new ArrayList<>(images.length);
        for (byte[][] image : images) {
            DMatrixD1 input = new DMatrixRMaj(1, image.length * image[0].length);
            for (int i = 0; i < image.length; i++) {
                for (int j = 0; j < image[0].length; j++) {
                    input.set(0, i * image[0].length + j, (image[i][j] & 0XFF) / 255.0);
                }
            }
            inputs.add(input);
        }
        return inputs;
    }
    public static List<DMatrixD1> convertLabelsToOutputs(byte[] labels) {
        List<DMatrixD1> outputs = new ArrayList<>();
        for (byte label : labels) {
            DMatrixD1 output = new DMatrixRMaj(1, 10);
            for (int i = 0; i < 10; i++) {
                output.set(0, i, label == i? 1:0);
            }
            outputs.add(output);
        }
        return outputs;
    }
}
