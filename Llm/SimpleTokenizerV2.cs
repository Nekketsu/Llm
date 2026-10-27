using System.Text.RegularExpressions;

public partial class SimpleTokenizerV2
{
    [GeneratedRegex(@"([,.:;?_!""())\']|--|\s)")]
    private static partial Regex SpacesAndPunctuation { get; }

    [GeneratedRegex(@"\s+(?<punctuation>[,.?!""()\'])")]
    private static partial Regex SpacesBeforePunctuation { get; }

    public const string EndOfText = "<|endoftext|>";
    public const string Unknown = "<|unk|>";

    private Dictionary<string, int> stringToInt;
    private Dictionary<int, string> intToString;

    public SimpleTokenizerV2(string rawText)
    {
        var preprocessed = Preprocess(rawText);

        var vocab = preprocessed
            .Order(StringComparer.Ordinal)
            .Distinct()
            .Concat([EndOfText, Unknown])
            .Index()
            .ToDictionary(pair => pair.Item, pair => pair.Index);

        stringToInt = vocab;
        intToString = vocab.ToDictionary(pair => pair.Value, pair => pair.Key);
    }

    public int[] Encode(string text)
    {
        var preprocessed = Preprocess(text);

        var ids = preprocessed.Select(s => stringToInt.GetValueOrDefault(s, stringToInt[Unknown])).ToArray();
        return ids;
    }

    public string Decode(int[] ids)
    {
        var text = string.Join(' ', ids.Select(i => intToString[i]));

        text = SpacesBeforePunctuation.Replace(text, "${punctuation}");
        return text;
    }

    private static IEnumerable<string> Preprocess(string text) =>
        SpacesAndPunctuation
            .Split(text)
            .Select(item => item.Trim())
            .Where(item => item is not "");
}