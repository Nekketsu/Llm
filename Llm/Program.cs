using Llm;
using Llm.Modules;
using Microsoft.ML.Tokenizers;
using System.ComponentModel.Design;
using System.Globalization;
using TorchSharp;
using TorchSharp.Modules;

CultureInfo.CurrentCulture = CultureInfo.GetCultureInfo("en-US");
torch.TensorStringStyle = TensorStringStyle.Numpy;
Console.OutputEncoding = System.Text.Encoding.UTF8;

var gptConfig124M = new GptConfig
{
    VocabSize = 50257,     // Vocabulary size
    ContextLength = 256,   // Context lenght
    EmbDim = 768,          // Embedding dimension
    NHeads = 12,           // Number of attention heads
    NLayers = 12,          // Number of layers
    DropRate = 0.1,        // Dropout rate,
    QkvBias = false        // Query-Key-Value bias
};


torch.manual_seed(123);
var model = new GPTModel(gptConfig124M);
model.eval();

var startContext = "Every effort moves you";
var tokenizer = TiktokenTokenizer.CreateForModel("gpt2");

var tokenIds = GenerateTextSimple(
    model: model,
    idx: TextToTokenIds(startContext, tokenizer),
    maxNewTokens: 10,
    contextSize: gptConfig124M.ContextLength);
Console.WriteLine($"Output text:\n{TokenIdsToText(tokenIds, tokenizer)}");

Console.WriteLine();
var inputs = torch.tensor(new long[,]
{
    { 16833, 3626, 6100 }, // every effort moves
    { 40, 1107, 588 } // I really like
});

var targets = torch.tensor(new long[,]
{
    { 3626, 6100, 345 }, // effort moves you
    { 1107, 588, 11311 } // really like cholocate
});

torch.Tensor logits;
using (torch.no_grad())
{
    logits = model.forward(inputs);
}
var probas = torch.softmax(logits, dim: -1);
Console.WriteLine($"{string.Join(", ", probas.shape)}");

tokenIds = torch.argmax(probas, dim: -1, keepdim: true);
Console.WriteLine($"Token IDs:\n{tokenIds.str()}");
Console.WriteLine($"Targets batch 1: {TokenIdsToText(targets[0], tokenizer)}");
Console.WriteLine($"Ouptputs batch 1: {TokenIdsToText(tokenIds[0].flatten(), tokenizer)}");

Console.WriteLine();
var textIdx = 0;
var targetProbas1 = probas[textIdx, torch.tensor(new long[] { 0, 1, 2 }), targets[textIdx]];
Console.WriteLine($"Text1: {targetProbas1.str()}");

textIdx = 1;
var targetProbas2 = probas[textIdx, torch.tensor(new long[] { 0, 1, 2 }), targets[textIdx]];
Console.WriteLine($"Text2: {targetProbas2.str()}");

var logProbas = torch.log(torch.cat([targetProbas1, targetProbas2]));
Console.WriteLine(logProbas.str());

var avgLogProbas = torch.mean(logProbas);
Console.WriteLine(avgLogProbas.str());

Console.WriteLine();
Console.WriteLine($"Logits shape: [{string.Join(", ", logits.shape)}]");
Console.WriteLine($"Targets shape: [{string.Join(", ", targets.shape)}]");

var logitsFlat = logits.flatten(0, 1);
var targetsFlat = targets.flatten();
Console.WriteLine($"Flattened logits: [{string.Join(", ", logitsFlat.shape)}]");
Console.WriteLine($"Flattened targets: [{string.Join(", ", targetsFlat.shape)}]");

var loss = torch.nn.functional.cross_entropy(logitsFlat, targetsFlat);
Console.WriteLine($"Loss: {loss.str()}");
var perplexity = torch.exp(loss);
Console.WriteLine($"Perplexity: {perplexity.str()}");


var filePath = "the-veredict.txt";

if (!Path.Exists(filePath))
{
    var url = "https://raw.githubusercontent.com/rasbt/LLMs-from-scratch/main/ch02/01_main-chapter-code/the-verdict.txt";
    var httpClient = new HttpClient();

    using var httpStream = await httpClient.GetStreamAsync(url);
    using var fileStream = File.Create(filePath);
    await httpStream.CopyToAsync(fileStream);
}

var textData = await File.ReadAllTextAsync(filePath);

Console.WriteLine();
var totalCharacters = textData.Length;
var totalTokens = tokenizer.EncodeToIds(textData).Count;
Console.WriteLine($"Characters: {totalCharacters}");
Console.WriteLine($"Tokens: {totalTokens}");

var trainRatio = 0.90;
var splitIdx = (int)(trainRatio * textData.Length);
var trainData = textData[..splitIdx];
var valData = textData[splitIdx..];

var trainLoader = GPTDataLoaderFactory.CreateDataloaderV1(
    trainData,
    batchSize: 2,
    maxLength: gptConfig124M.ContextLength,
    stride: gptConfig124M.ContextLength,
    dropLast: true,
    shuffle: true,
    numWorkers: 0);

var valLoader = GPTDataLoaderFactory.CreateDataloaderV1(
    valData,
    batchSize: 2,
    maxLength: gptConfig124M.ContextLength,
    stride: gptConfig124M.ContextLength,
    dropLast: true,
    shuffle: true,
    numWorkers: 0);

Console.WriteLine();
Console.WriteLine("Train loader:");
foreach (var batch in trainLoader)
{
    var x = batch["InputIds"];
    var y = batch["TargetIds"];
    Console.WriteLine($"[{string.Join(", ", x.shape)}] [{string.Join(", ", y.shape)}] ");
}
Console.WriteLine("Validation loader:");
foreach (var batch in valLoader)
{
    var x = batch["InputIds"];
    var y = batch["TargetIds"];
    Console.WriteLine($"[{string.Join(", ", x.shape)}] [{string.Join(", ", y.shape)}] ");
}

var device = torch.device(torch.cuda.is_available() ? DeviceType.CUDA : DeviceType.CPU);
model.to(device);
torch.Tensor trainLoss;
torch.Tensor valLoss;
using (torch.no_grad())
{
    trainLoss = CalcLossLoader(trainLoader, model, device);
    valLoss = CalcLossLoader(valLoader, model, device);
}
Console.WriteLine();
Console.WriteLine($"Training loss: {trainLoss.str()}");
Console.WriteLine($"Validation loss: {valLoss.str()}");

Console.WriteLine();
torch.manual_seed(123);
model = new GPTModel(gptConfig124M);
model.to(device);
var optimizer = torch.optim.AdamW(model.parameters(), lr: 0.0004, weight_decay: 0.1);
var numEpocs = 10;
var (trainLosses, valLosses, tokensSeen) = TrainModelSimple(
    model, trainLoader, valLoader, optimizer, device,
    numEpocs: numEpocs, evalFreq: 5, evalIter: 5,
    startContext: "Every effort moves you", tokenizer: tokenizer);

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

torch.Tensor TextToTokenIds(string text, Tokenizer tokenizer)
{
    var encoded = tokenizer.EncodeToIds(text);
    var encodedTensor = torch.tensor([.. encoded]).unsqueeze(0);
    return encodedTensor;
}

string TokenIdsToText(torch.Tensor tokenIds, Tokenizer tokenizer)
{
    var flat = tokenIds.squeeze(0);
    return tokenizer.Decode(flat.data<long>().Select(t => (int)t));
}

torch.Tensor CalcLossBatch(torch.Tensor inputBatch, torch.Tensor targetBatch, GPTModel model, torch.Device device)
{
    inputBatch = inputBatch.to(device);
    targetBatch = targetBatch.to(device);
    var logits = model.forward(inputBatch);
    var loss = torch.nn.functional.cross_entropy(logits.flatten(0, 1), targetBatch.flatten());
    return loss;
}

torch.Tensor CalcLossLoader(DataLoader dataLoader, GPTModel model, torch.Device device, long? numBatches = null)
{
    var totalLoss = 0F;
    if (dataLoader.Count == 0)
    {
        return float.NaN;
    }
    else if (!numBatches.HasValue)
    {
        numBatches = dataLoader.Count;
    }
    else
    {
        numBatches = Math.Min(numBatches.Value, dataLoader.Count);
    }

    foreach (var (i, batch) in dataLoader.Index())
    {
        var inputBatch = batch["InputIds"];
        var targetBatch = batch["TargetIds"];
        if (i < numBatches)
        {
            var loss = CalcLossBatch(inputBatch, targetBatch, model, device);
            totalLoss += loss.item<float>();
        }
        else
        {
            break;
        }
    }
    return totalLoss / numBatches;
}

(torch.Tensor, List<torch.Tensor>, List<long>) TrainModelSimple(GPTModel model, DataLoader trainLoader, DataLoader vaLoader,
    torch.optim.Optimizer optimizer, torch.Device device, int numEpocs,
    int evalFreq, int evalIter, string startContext, Tokenizer tokenizer)
{
    (List<torch.Tensor> trainLosses, List<torch.Tensor> valLosses, List<long> trackTokenSeen) = ([], [], []);
    var (tokensSeen, globalStep) = (0L, -1);

    for (int epoch = 0; epoch < numEpocs; epoch++)
    {
        model.train();
        foreach (var batch in trainLoader)
        {
            var inputBatch = batch["InputIds"];
            var targetBatch = batch["TargetIds"];
            optimizer.zero_grad();
            var loss = CalcLossBatch(inputBatch, targetBatch, model, device);
            loss.backward();
            optimizer.step();
            tokensSeen += inputBatch.numel();
            globalStep += 1;

            if (globalStep % evalFreq == 0)
            {
                (trainLoss, valLoss) = EvaluateModel(model, trainLoader, valLoader, device, evalIter);
                trainLosses.Add(trainLoss);
                valLosses.Add(valLoss);
                trackTokenSeen.Add(tokensSeen);
                Console.WriteLine($"Ep {epoch + 1} (Step {globalStep:D6}): Train loss {trainLoss.str()}, Val loss: {valLoss.str()}");
            }
        }

        GenerateAndPrintSample(model, tokenizer, device, startContext);
    }
    return (trainLoss, valLosses, trackTokenSeen);
}

(torch.Tensor trainLoss, torch.Tensor valLoss) EvaluateModel(GPTModel model, DataLoader trainLoader, DataLoader valLoader, torch.Device device, int evalIter)
{
    model.eval();
    torch.Tensor trainLoss;
    torch.Tensor valLoss;

    using (torch.no_grad())
    {
        trainLoss = CalcLossLoader(trainLoader, model, device, numBatches: evalIter);
        valLoss = CalcLossLoader(valLoader, model, device, numBatches: evalIter);
    }
    model.train();
    return (trainLoss, valLoss);
}


void GenerateAndPrintSample(GPTModel model, Tokenizer tokenizer, torch.Device device, string startContext)
{
    model.eval();
    var contextSize = model.PosEmb.weight.shape[0];
    var encoded = TextToTokenIds(startContext, tokenizer).to(device);
    torch.Tensor tokenIds;
    using (torch.no_grad())
    {
        tokenIds = GenerateTextSimple(model: model, idx: encoded, maxNewTokens: 50, contextSize: (int)contextSize);
    }
    var decodedText = TokenIdsToText(tokenIds, tokenizer);
    Console.WriteLine(decodedText.Replace('\n', ' '));
    model.train();
}