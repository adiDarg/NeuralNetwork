package NeuralNetwork;


import NeuralNetwork.ActivationFunctions.ReLU;
import NeuralNetwork.MNISTDataset.MNISTData;
import NeuralNetwork.MNISTDataset.MNISTDatasetExtractor;
import NeuralNetwork.MNISTDataset.TrainingDataGenerator;
import NeuralNetwork.NetworkCode.NetworkManager;
import NeuralNetwork.NetworkCode.NeuralNetwork;
import NeuralNetwork.WeightInitialization.KaimingHe.KaimingHeInitialization;
import org.ejml.data.DMatrixD1;

import java.util.List;

public class Main {
    public static void main(String[] args) throws Exception {
        MNISTDatasetExtractor datasetExtractor = new MNISTDatasetExtractor(
                "src/main/java/NeuralNetwork/MNISTDataset/Files/train-labels.idx1-ubyte",
                "src/main/java/NeuralNetwork/MNISTDataset/Files/train-images.idx3-ubyte",
                "src/main/java/NeuralNetwork/MNISTDataset/Files/t10k-labels.idx1-ubyte",
                "src/main/java/NeuralNetwork/MNISTDataset/Files/t10k-images.idx3-ubyte");
        MNISTData data = datasetExtractor.readDataset();
        List<DMatrixD1> inputsTrain = TrainingDataGenerator.convertImagesToInputs(data.trainImagesData());
        List<DMatrixD1> outputsTrain = TrainingDataGenerator.convertLabelsToOutputs(data.trainLabelsData());
        List<DMatrixD1> inputsTest = TrainingDataGenerator.convertImagesToInputs(data.testImagesData());
        List<DMatrixD1> outputsTest = TrainingDataGenerator.convertLabelsToOutputs(data.testLabelsData());

        int inputSize = inputsTrain.get(0).numCols;
        int outputSize = outputsTrain.get(0).numCols;
        NeuralNetwork neuralNetwork = new NeuralNetwork(
                List.of(4, 32, outputSize),
                inputSize,
                new ReLU(),
                0.05,
                new KaimingHeInitialization(inputSize, true)
        );
        int numBatches = 1000;
        int batchSize = inputsTrain.size() / numBatches;
        NetworkManager networkManager = new NetworkManager(neuralNetwork, batchSize);
        networkManager.train(inputsTrain, outputsTrain);
        System.out.println(neuralNetwork);
        System.out.println("Average error for test:" + networkManager.test(inputsTest, outputsTest));
    }
}
