using TorchSharp;

namespace Llm.Modules;

public class DummyGPTModel : torch.nn.Module<torch.Tensor, torch.Tensor>
{
    private TorchSharp.Modules.Embedding tokEmb;
    private TorchSharp.Modules.Embedding posEmb;
    private TorchSharp.Modules.Dropout dropEmb;
    private TorchSharp.Modules.Sequential trfBlocks;
    private DummyLayerNorm finalNorm;
    private TorchSharp.Modules.Linear outHead;

    public DummyGPTModel(GptConfig cfg) : base(nameof(DummyGPTModel))
    {
        tokEmb = torch.nn.Embedding(cfg.VocabSize, cfg.EmbDim);
        posEmb = torch.nn.Embedding(cfg.ContextLength, cfg.EmbDim);
        dropEmb = torch.nn.Dropout(cfg.DropRate);
        trfBlocks = torch.nn.Sequential(Enumerable.Range(0, cfg.NLayers).Select(_ => new DummyTransformerBlock(cfg)));
        finalNorm = new(cfg.EmbDim);
        outHead = torch.nn.Linear(cfg.EmbDim, cfg.VocabSize, hasBias: false);

        RegisterComponents();
    }

    public override torch.Tensor forward(torch.Tensor inIdx)
    {
        var (batchSize, seqLen) = (inIdx.shape[0], inIdx.shape[1]);
        var tokEmbeds = tokEmb.forward(inIdx);
        var posEmbeds = posEmb.forward(torch.arange(seqLen, device: inIdx.device));
        var x = tokEmbeds + posEmbeds;
        x = dropEmb.forward(x);
        x = trfBlocks.forward(x);
        x = finalNorm.forward(x);
        var logits = outHead.forward(x);
        return logits;
    }
}
