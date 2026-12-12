package NeuralNetwork;

import NeuralNetwork.ActivationFunctions.ReLU;
import NeuralNetwork.LossFunctions.SoftmaxCrossEntropyLoss;
import NeuralNetwork.MNISTDataset.MNISTData;
import NeuralNetwork.MNISTDataset.MNISTDatasetExtractor;
import NeuralNetwork.MNISTDataset.TrainingDataGenerator;
import NeuralNetwork.NetworkCode.NetworkManager;
import NeuralNetwork.NetworkCode.NeuralNetwork;
import NeuralNetwork.WeightInitialization.KaimingHe.KaimingHeInitialization;
import org.ejml.data.DMatrixD1;

import javax.swing.*;
import java.util.Collections;
import java.util.List;
import java.util.Random;

public class Main {
    private static final String DATA_DIR = "src/main/java/NeuralNetwork/MNISTDataset/Files/";

    public static void main(String[] args) throws Exception {
        MNISTData raw = new MNISTDatasetExtractor(
                DATA_DIR + "train-labels.idx1-ubyte", DATA_DIR + "train-images.idx3-ubyte",
                DATA_DIR + "t10k-labels.idx1-ubyte",  DATA_DIR + "t10k-images.idx3-ubyte"
        ).readDataset();

        List<DMatrixD1> xTrain = TrainingDataGenerator.convertImagesToInputs(raw.trainImagesData());
        List<DMatrixD1> yTrain = TrainingDataGenerator.convertLabelsToOutputs(raw.trainLabelsData());
        List<DMatrixD1> xTest  = TrainingDataGenerator.convertImagesToInputs(raw.testImagesData());
        List<DMatrixD1> yTest  = TrainingDataGenerator.convertLabelsToOutputs(raw.testLabelsData());

        int inputSize = xTrain.get(0).numCols;
        int outputSize = yTrain.get(0).numCols;

        NeuralNetwork nn = new NeuralNetwork(
                List.of(32, 16, outputSize), inputSize, new ReLU(), 0.01,
                new KaimingHeInitialization(inputSize, true)
        );
        NetworkManager manager = new NetworkManager(nn, 64, new SoftmaxCrossEntropyLoss());

        double[] accuracies = trainAndEvaluate(manager, xTrain, yTrain, xTest, yTest, 20);
        showAccuracyChart(accuracies);
    }

    private static double[] trainAndEvaluate(NetworkManager manager,
                                             List<DMatrixD1> xTrain, List<DMatrixD1> yTrain,
                                             List<DMatrixD1> xTest, List<DMatrixD1> yTest,
                                             int epochs) throws Exception {
        double[] accuracies = new double[epochs + 1];
        accuracies[0] = manager.test(xTest, yTest);

        for (int epoch = 1; epoch <= epochs; epoch++) {
            shufflePaired(xTrain, yTrain);
            System.out.printf("Starting epoch %d...%n", epoch);
            long start = System.nanoTime();

            manager.train(xTrain, yTrain);
            accuracies[epoch] = manager.test(xTest, yTest);

            System.out.printf("Finished epoch %d (%.2fs)%n", epoch, (System.nanoTime() - start) * 1e-9);
        }
        return accuracies;
    }

    private static void shufflePaired(List<DMatrixD1> inputs, List<DMatrixD1> outputs) {
        long seed = System.nanoTime();
        Collections.shuffle(inputs, new Random(seed));
        Collections.shuffle(outputs, new Random(seed));
    }

    private static void showAccuracyChart(double[] accuracies) {
        SwingUtilities.invokeLater(() -> {
            JFrame frame = new JFrame("Test Accuracy per Epoch");
            frame.setDefaultCloseOperation(JFrame.EXIT_ON_CLOSE);
            frame.setSize(700, 450);
            frame.add(new AccuracyPlotPanel(accuracies));
            frame.setLocationRelativeTo(null);
            frame.setVisible(true);
        });
    }
}