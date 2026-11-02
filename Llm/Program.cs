using Llm.Modules;
using Microsoft.ML.Tokenizers;
using System.Globalization;
using TorchSharp;

CultureInfo.CurrentCulture = CultureInfo.GetCultureInfo("en-US");
torch.TensorStringStyle = TensorStringStyle.Numpy;
Console.OutputEncoding = System.Text.Encoding.UTF8;

var filePath = "the-veredict.txt";

if (!Path.Exists(filePath))
{
    var url = "https://raw.githubusercontent.com/rasbt/LLMs-from-scratch/main/ch02/01_main-chapter-code/the-verdict.txt";
    var httpClient = new HttpClient();

    using var httpStream = await httpClient.GetStreamAsync(url);
    using var fileStream = File.Create(filePath);
    await httpStream.CopyToAsync(fileStream);
}

var rawText = await File.ReadAllTextAsync(filePath);

var gptConfig124M = new GptConfig
{
    VocabSize = 50257,     // Vocabulary size
    ContextLength = 1024,  // Context lenght
    EmbDim = 768,          // Embedding dimension
    NHeads = 12,           // Number of attention heads
    NLayers = 12,          // Number of layers
    DropRate = 0.1,        // Dropout rate,
    QkvBias = false        // Query-Key-Value bias
};

var tokenizer = TiktokenTokenizer.CreateForModel("gpt2");

torch.manual_seed(123);
var model = new GPTModel(gptConfig124M);

Console.WriteLine();
var totalParams = model.parameters().Sum(p => p.numel());
Console.WriteLine($"Total number of parameters: {totalParams}");

Console.WriteLine();
Console.WriteLine($"Token embedding layer shape: [{string.Join(", ", model.TokEmb.weight!.shape)}]");
Console.WriteLine($"Output layer shape: [{string.Join(", ", model.OutHead.weight.shape)}]");

Console.WriteLine();
var totalParamsGpt = totalParams - model.OutHead.parameters().Sum(p => p.numel());
Console.WriteLine($"Number of trainable parameters considering weight tying: {totalParamsGpt}");

Console.WriteLine();
var totalSizeBytes = totalParams * 4;
var totalSizeMb = totalSizeBytes / (1024.0 * 1024.0);
Console.WriteLine($"Total size of the model: {totalSizeMb:F2} MB");

Console.WriteLine();
var startContext = "Hello, I am";
Console.WriteLine(startContext);
var encoded = tokenizer.EncodeToIds(startContext);
Console.WriteLine($"Encoded: [{string.Join(", ", encoded)}]");
var encodedTensor = torch.tensor([.. encoded]).unsqueeze(0);
Console.WriteLine($"Encoded tensor shape: [{string.Join(", ", encodedTensor.shape)}]");

model.eval();
var @out = GenerateTextSimple(
    model: model,
    idx: encodedTensor,
    maxNewTokens: 6,
    contextSize: gptConfig124M.ContextLength);
Console.WriteLine($"Output: {@out.str()}");
Console.WriteLine($"Output length: {@out[0].shape[0]}");

var decodedText = tokenizer.Decode(@out.squeeze(0).data<long>().Select(i => (int)i));
Console.WriteLine(decodedText);

torch.Tensor GenerateTextSimple(GPTModel model, torch.Tensor idx, int maxNewTokens, int contextSize)
{
    torch.Tensor logits;

    for (var i = 0; i < maxNewTokens; i++)
    {
        var idxCond = idx[.., ^contextSize..];
        using (torch.no_grad())
        {
            logits = model.forward(idxCond);
        }
        logits = logits[.., ^1, ..];
        var probas = torch.softmax(logits, dim: -1);
        var idxNext = torch.argmax(probas, dim: -1, keepdim: true);
        idx = torch.cat([idx, idxNext], dim: 1);
    }

    return idx;
}