package NeuralNetwork.MNISTDataset;

public record MNISTData(byte[] trainLabelsData, byte[][][] trainImagesData,
                        byte[] testLabelsData, byte[][][] testImagesData,
                        int imageWidth, int imageHeight) {
}
