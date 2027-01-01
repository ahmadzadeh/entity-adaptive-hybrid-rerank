export interface EmbedOptions {
  dense: boolean;
  multiVector: boolean;
  abortSignal?: AbortSignal;
}

export interface TextEmbedding {
  dense?: number[];
  multiVector?: number[][];
}

export interface TextEmbedder {
  embed(texts: string[], options: EmbedOptions): Promise<TextEmbedding[]>;
}
