using TorchSharp;

namespace Llm.Modules;

public class FeedForward : torch.nn.Module<torch.Tensor, torch.Tensor>
{
    private TorchSharp.Modules.Sequential layers;

    public FeedForward(GptConfig cfg) : base(nameof(FeedForward))
    {
        layers = torch.nn.Sequential(
            torch.nn.Linear(cfg.EmbDim, 4 * cfg.EmbDim),
            new GELU(),
            torch.nn.Linear(4 * cfg.EmbDim, cfg.EmbDim)
        );
        RegisterComponents();
    }

    public override torch.Tensor forward(torch.Tensor x)
    {
        return layers.forward(x);
    }
}
