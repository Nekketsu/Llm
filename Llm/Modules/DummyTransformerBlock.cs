using TorchSharp;

namespace Llm.Modules;

public class DummyTransformerBlock : torch.nn.Module<torch.Tensor, torch.Tensor>
{
    public DummyTransformerBlock(GptConfig cfg) : base(nameof(DummyTransformerBlock))
    {
        RegisterComponents();
    }

    public override torch.Tensor forward(torch.Tensor x)
    {
        return x.clone();
    }
}
