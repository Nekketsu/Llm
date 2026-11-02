using TorchSharp;

namespace Llm.Modules;

public class DummyLayerNorm : torch.nn.Module<torch.Tensor, torch.Tensor>
{
    public DummyLayerNorm(long normalizedShape, float eps = 1e-5f) : base(nameof(DummyLayerNorm))
    {
        RegisterComponents();
    }

    public override torch.Tensor forward(torch.Tensor x)
    {
        return x.clone();
    }
}
