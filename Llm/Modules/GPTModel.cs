using TorchSharp;

namespace Llm.Modules;

public class GPTModel : torch.nn.Module<torch.Tensor, torch.Tensor>
{
    public TorchSharp.Modules.Embedding TokEmb { get; }
    public TorchSharp.Modules.Embedding PosEmb { get; }
    public TorchSharp.Modules.Dropout DropEmb { get; }

    public TorchSharp.Modules.Sequential TrfBlocks { get; }

    public LayerNorm FinalNorm { get; }
    public TorchSharp.Modules.Linear OutHead { get; }

    public GPTModel(GptConfig cfg) : base(nameof(GPTModel))
    {
        TokEmb = torch.nn.Embedding(cfg.VocabSize, cfg.EmbDim);
        PosEmb = torch.nn.Embedding(cfg.ContextLength, cfg.EmbDim);
        DropEmb = torch.nn.Dropout(cfg.DropRate);
        TrfBlocks = torch.nn.Sequential(
        [.. Enumerable.Range(0, cfg.NLayers).Select(_ => new TransformerBlock(cfg))]);
        FinalNorm = new(cfg.EmbDim);
        OutHead = torch.nn.Linear(cfg.EmbDim, cfg.VocabSize, hasBias: false);

        RegisterComponents();
    }

    public override torch.Tensor forward(torch.Tensor inIdx)
    {
        var (batchSize, seqLen) = (inIdx.shape[0], inIdx.shape[1]);
        var tokEmbeds = TokEmb.forward(inIdx);
        var posEmbeds = PosEmb.forward(torch.arange(seqLen, device: inIdx.device));

        var x = tokEmbeds + posEmbeds;
        x = DropEmb.forward(x);
        x = TrfBlocks.forward(x);
        x = FinalNorm.forward(x);
        var logits = OutHead.forward(x);
        return logits;
    }
}
