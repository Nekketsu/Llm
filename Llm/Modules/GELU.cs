using TorchSharp;

namespace Llm.Modules;

public class GELU : torch.nn.Module<torch.Tensor, torch.Tensor>
{
    public GELU() : base(nameof(GELU))
    {
        RegisterComponents();
    }

    public override torch.Tensor forward(torch.Tensor x)
    {
        return 0.5 * x * (1 + torch.tanh(Math.Sqrt(2 / Math.PI) * (x + 0.044715 * torch.pow(x, 3))));
    }
}
