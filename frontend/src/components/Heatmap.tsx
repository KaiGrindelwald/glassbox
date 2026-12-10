// Shared heatmap: CSS-grid of cells colored by value in [0, 1].
// No chart library — a few hundred divs render fine at our sizes (L <= 64).

interface Props {
  values: number[][]; // rows x cols, each in [0, 1]
  rowLabels: string[];
  colLabels: string[];
  cellTitle?: (r: number, c: number, v: number) => string;
}

function color(v: number): string {
  // white -> blue ramp, readable in both themes on a light cell background
  const light = Math.round(255 - v * 175);
  return `rgb(${light}, ${light}, 255)`;
}

export default function Heatmap({ values, rowLabels, colLabels, cellTitle }: Props) {
  return (
    <div className="heatmap-scroll">
      <table className="heatmap">
        <thead>
          <tr>
            <th />
            {colLabels.map((c, i) => (
              <th key={i} className="heatmap-col-label">
                {c}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {values.map((row, r) => (
            <tr key={r}>
              <th className="heatmap-row-label">{rowLabels[r]}</th>
              {row.map((v, c) => (
                <td
                  key={c}
                  className="heatmap-cell"
                  style={{ background: color(v) }}
                  title={cellTitle ? cellTitle(r, c, v) : v.toFixed(3)}
                />
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
