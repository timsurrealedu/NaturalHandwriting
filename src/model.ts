export type PaperStyle = 'blank' | 'lined' | 'grid' | 'dot';
export type PaperTheme = 'yellow' | 'white';
export type PageLayout = 'auto' | 'compact' | 'flow';
export type BlockRole = 'auto' | 'prose' | 'calculation' | 'given' | 'figure' | 'summary' | 'aside';
export type BlockSpan = 'auto' | 'full' | 'two-thirds' | 'half' | 'third';
export type BlockAlign = 'left' | 'center' | 'right';
export interface BlockLayout { role?: BlockRole; span?: BlockSpan; align?: BlockAlign; group?: string; breakBefore?: boolean }
export interface Paper { style: PaperStyle; color: string; lineColor: string; spacing: number }
export const PAPER_THEMES: Record<PaperTheme, Paper> = {
  yellow: { style: 'lined', color: '#fef4c3', lineColor: '#b4a36e', spacing: 28 },
  white: { style: 'lined', color: '#fffefb', lineColor: '#dce3e8', spacing: 28 },
};
export const DEFAULT_PAPER: Paper = PAPER_THEMES.yellow;
export function paperThemeOf(paper: Paper): PaperTheme {
  return paper.color.toLowerCase() === PAPER_THEMES.yellow.color ? 'yellow' : 'white';
}
export interface Point { x: number; y: number; p: number; t: number }
export interface Stroke { id: string; tool: 'pen' | 'highlighter'; color: string; width: number; points: Point[]; rendering?: 'direct' | 'smooth'; pressureSensitive?: boolean }
export interface Page { id: string; paper: Paper; width: number; height: number; strokes: Stroke[] }
export interface FormulaToken { text: string; x: number; y: number; width: number; height: number; rule?: boolean }
export interface TreeNode { label: string; children?: TreeNode[] }
export type DiagramShape = 'line' | 'arrow' | 'curved_arrow' | 'double_arrow' | 'dashed_line' | 'dashed_arrow' | 'rectangle' | 'square' | 'rounded' | 'circle' | 'ellipse' | 'triangle' | 'right_triangle' | 'parallelogram' | 'trapezoid' | 'polygon' | 'diamond' | 'brace' | 'label' | 'polyline' | 'freehand' | 'arc' | 'right_angle' | 'point' | 'cube' | 'cylinder' | 'cone' | 'number_line';
export type Block =
  | { id: string; kind: 'text' | 'heading'; text: string; layout?: BlockLayout }
  | { id: string; kind: 'math'; latex: string; tokens?: FormulaToken[]; width?: number; height?: number; layout?: BlockLayout }
  | { id: string; kind: 'plot'; expression: string; xmin: number; xmax: number; ymin?: number; ymax?: number; series?: number[][]; mode?: 'line' | 'scatter' | 'bar'; labels?: boolean; xLabel?: string; yLabel?: string; arrows?: boolean; grid?: boolean; layout?: BlockLayout }
  | { id: string; kind: 'table'; headers?: string[]; rows: string[][]; footer?: string[]; borders?: 'open' | 'full' | 'horizontal' | 'minimal'; columnWidths?: number[]; columnAlign?: ('auto' | 'left' | 'center' | 'right')[]; layout?: BlockLayout }
  | { id: string; kind: 'tree'; root: TreeNode; orientation?: 'top-down' | 'left-right'; nodeShape?: 'none' | 'underline' | 'box' | 'pill' | 'circle'; edgeStyle?: 'straight' | 'curved' | 'elbow'; layout?: BlockLayout }
  | { id: string; kind: 'diagram'; elements: { shape: DiagramShape; x: number; y: number; width: number; height: number; label?: string; fill?: 'none' | 'hatch' | 'crosshatch'; dashed?: boolean; labelPos?: string; sides?: number }[]; layout?: BlockLayout };
export interface PageSpec { title: string; paper: Paper; layout?: PageLayout; blocks: Block[] }
export interface Reference { id: string; name: string; kind: 'text' | 'symbol' | 'drawing'; label: string; width: number; height: number; motionSource: 'inferred' | 'recorded' }
export interface Profile {
  id: string; name: string; revision: number; references: Reference[]; motionSource: 'inferred' | 'recorded';
  style: { height: number; slant?: number; spacing?: number; width: number; variation: number; pressure: number; speed: number };
  dynamics?: { mean_pressure: number; pressure_std: number; median_speed: number; micro_tremor_rad: number; baseline_drift: number; slant_std: number };
  layoutStyle?: { margin_jitter: number; line_spacing_jitter: number; overshoot: number; corner_roundness: number; tree_orientation: 'top-down' | 'left-right'; tree_node_shape: 'none' | 'underline' | 'box' | 'pill' | 'circle'; table_borders: 'open' | 'full' | 'horizontal' | 'minimal' };
  symbols: Record<string, string[]>;
}
export interface Health { handwriting: { ready: boolean; dependencies: boolean; checkpoint: boolean; imageEncoder: boolean; verified: boolean }; chat: { connected: boolean; ready: boolean; model: string }; lan: boolean }
export interface Job { id: string; state: 'queued' | 'running' | 'completed' | 'failed' | 'canceled'; progress: number; message: string; notebookId?: string; warnings?: string[]; seconds?: number }
export interface Notebook {
  id: string; title: string; kind: 'notebook'; folderId: null; content: string; pages: Page[];
  createdAt: number; updatedAt: number; openedAt: number; revision: number; starred: boolean; trashedAt: null; tags: string[];
  spec: PageSpec; blocks: { id: string; kind: string; strokeIds: string[]; pages: string[] }[];
  generation: { seed: number; profileId: string; profileRevision: number; motionSource: 'inferred' | 'recorded'; warnings: string[]; seconds: number; blockSeeds: Record<string, number> };
}
export interface NotebookSummary { id: string; title: string; updatedAt: number; revision: number; pageCount: number }
