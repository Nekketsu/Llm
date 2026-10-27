using Microsoft.ML.Tokenizers;
using TorchSharp.Modules;

namespace Llm;

public class GPTDataLoaderFactory
{
    public static DataLoader CreateDataloaderV1(
        string text, int batchSize = 4, int maxLength = 256,
        int stride = 128, bool shuffle = true, bool dropLast = true,
        int numWorkers = 0)
    {
        var tokenizer = TiktokenTokenizer.CreateForModel("gpt2");

        var dataset = new GPTDatasetV1(text, tokenizer, maxLength, stride);
        var dataLoader = new DataLoader(
            dataset,
            batchSize: batchSize,
            shuffle: shuffle,
            drop_last: dropLast,
            num_worker: numWorkers);

        return dataLoader;
    }
}
