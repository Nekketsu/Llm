using TorchSharp;

namespace Llm.Modules;

public class TransformerBlock : torch.nn.Module<torch.Tensor, torch.Tensor>
{
    public MultiHeadAttention Att { get; }
    public FeedForward Ff { get; }
    public LayerNorm Norm1 { get; }
    public LayerNorm Norm2 { get; }
    public TorchSharp.Modules.Dropout DropShortcut { get; }

    public TransformerBlock(GptConfig cfg) : base(nameof(TransformerBlock))
    {
        Att = new(
            dIn: cfg.EmbDim,
            dOut: cfg.EmbDim,
            contextLength: cfg.ContextLength,
            numHeads: cfg.NHeads,
            dropout: cfg.DropRate,
            qkvBias: cfg.QkvBias);
        Ff = new(cfg);
        Norm1 = new(cfg.EmbDim);
        Norm2 = new(cfg.EmbDim);
        DropShortcut = torch.nn.Dropout(cfg.DropRate);

        RegisterComponents();
    }

    public override torch.Tensor forward(torch.Tensor x)
    {
        var shortcut = x;
        x = Norm1.forward(x);
        x = Att.forward(x);
        x = DropShortcut.forward(x);
        x += shortcut;

        shortcut = x;
        x = Norm2.forward(x);
        x = Ff.forward(x);
        x = DropShortcut.forward(x);
        x += shortcut;

        return x;
    }
}
