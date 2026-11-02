using TorchSharp;

namespace Llm.Modules;

public class LayerNorm : torch.nn.Module<torch.Tensor, torch.Tensor>
{
    private float eps = 1e-5f;
    private TorchSharp.Modules.Parameter scale;
    private TorchSharp.Modules.Parameter shift;

    public LayerNorm(long embDim) : base(nameof(LayerNorm))
    {
        scale = torch.nn.Parameter(torch.ones(embDim));
        shift = torch.nn.Parameter(torch.zeros(embDim));

        RegisterComponents();
    }

    public override torch.Tensor forward(torch.Tensor x)
    {
        var mean = x.mean(dimensions: [-1], keepdim: true);
        var @var = x.var(dim: -1, keepdim: true, unbiased: false);
        var normX = (x - mean) / torch.sqrt(@var + eps);

        return scale * normX + shift;
    }
}