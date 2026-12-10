package NeuralNetwork.MNISTDataset;

import java.io.File;
import java.nio.ByteBuffer;
import java.nio.file.Files;

public class MNISTDatasetExtractor {
    private final String trainLabelsPathName;
    private final String trainImagesPathName;
    private final String testLabelsPathName;
    private final String testImagesPathName;
    private int imageWidth = -1;
    private int imageHeight = -1;

    public MNISTDatasetExtractor(String trainLabelsPathName, String trainImagesPathName, String testLabelsPathName, String testImagesPathName) {
        this.trainLabelsPathName = trainLabelsPathName;
        this.trainImagesPathName = trainImagesPathName;
        this.testLabelsPathName = testLabelsPathName;
        this.testImagesPathName = testImagesPathName;
    }

    public MNISTData readDataset() throws Exception {
        byte[] trainLabelsData = readLabelsFile(trainLabelsPathName);
        byte[][][] trainImagesData = readImagesFile(trainImagesPathName);
        byte[] testLabelsData = readLabelsFile(testLabelsPathName);
        byte[][][] testImagesData = readImagesFile(testImagesPathName);
        return new MNISTData(trainLabelsData, trainImagesData, testLabelsData, testImagesData, imageWidth, imageHeight);
    }

    private byte[] readLabelsFile(String path) throws Exception {
        // Initialize file
        File file = new File(path);
        ByteBuffer byteBuffer = ByteBuffer.wrap(Files.readAllBytes(file.toPath()));
        byteBuffer.rewind();

        // Read 2 integers: magic number and file size
        int magic = byteBuffer.getInt();
        if (magic != 2049) {
            throw new Exception("Expected " + 2049 + " but got " + byteBuffer.getInt() + " from " + file.getName());
        }
        int size = byteBuffer.getInt();
        byte[] labelData = new byte[size];
        byteBuffer.get(labelData);
        return labelData;
    }

    private byte[][][] readImagesFile(String path) throws Exception {
        File file = new File(path);
        ByteBuffer byteBuffer = ByteBuffer.wrap(Files.readAllBytes(file.toPath()));
        byteBuffer.rewind();

        // Read 4 integers: magic, size, rows, cols
        int magic = byteBuffer.getInt();
        if (magic != 2051) {
            throw new Exception("Expected 2051 but got " + magic + " from " + file.getName());
        }
        int size = byteBuffer.getInt();
        int cols = byteBuffer.getInt();
        int rows = byteBuffer.getInt();
        if (imageWidth == -1){
            imageWidth = rows;
        }
        else if (imageWidth != rows){
            throw new Exception("Image row size mismatch");
        }
        if (imageHeight == -1){
            imageHeight = cols;
        }
        else if (imageHeight != cols){
            throw new Exception("Image height mismatch");
        }
        byte[] imageData = new byte[size * rows * cols];
        byteBuffer.get(imageData);
        byte[][][] images = new byte[size][rows][cols];
        for (int i = 0; i < size; i++) {
            int offset = i * rows * cols;
            for (int j = 0; j < rows; j++) {
                System.arraycopy(imageData, offset + j * cols, images[i][j], 0, cols);
            }
        }
        return images;
    }

}
