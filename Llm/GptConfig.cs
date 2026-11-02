public class GptConfig
{
    public long VocabSize { get; init; }
    public int ContextLength { get; init; }
    public long EmbDim { get; init; }
    public int NHeads { get; init; }
    public int NLayers { get; init; }
    public double DropRate { get; init; }
    public bool QkvBias { get; init; }
}