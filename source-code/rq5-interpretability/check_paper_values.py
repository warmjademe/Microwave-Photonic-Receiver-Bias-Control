"""Check regenerated RQ5 results against the archived tables and print the manuscript numbers."""
from pathlib import Path
import pandas as pd
from paths import EVIDENCE, WORK


def main():
    for table in ('feature_summary', 'where_BOLT_saves_bits', 'regime_cross_batch',
                  'regime_selected_current', 'passband_control_groups'):
        actual = pd.read_csv(WORK / (table + '.csv'))
        expected = pd.read_csv(EVIDENCE / (table + '.csv'))
        pd.testing.assert_frame_equal(actual, expected, check_dtype=False, rtol=1e-8, atol=1e-9)
    results = pd.read_csv(WORK/'where_BOLT_saves_bits.csv')
    groups = results.query("factor == 'direction40vs32'").set_index('group')
    total = results.query("factor == 'all'").iloc[0]
    assert groups.windows.sum() == total.windows and groups.net_bits_saved.sum() == total.net_bits_saved
    rows = results.query("factor == 'direction40vs32' or factor == 'all'")
    print(rows[['group','windows','best_baseline_BER_pct','BOLT_BER_pct','net_bits_saved']].to_string(index=False))
    lower = groups.loc['32better']
    pct = 100 * lower.net_bits_saved / total.net_bits_saved
    print(f'Lower-current group: {lower.windows/total.windows:.1%} of windows, {pct:.1f}% of net errors prevented.')
    curve = pd.read_csv(WORK/'passband_control_groups.csv').query('input_dBm == -91')
    fig = curve.pivot(index='target_C',columns='width_GHz',values='effect_pp')
    assert len(fig)==5 and list(fig.columns)==[0,50]
    print('Figure 5: BER(40 mA) minus BER(32 mA), percentage points. Width 0 denotes all-pass.')
    print(fig.round(3).to_string())
    template = Path(__file__).with_name('passband_plot.tex.in').read_text()
    for width, tag in ((50, 'FINITE_POINTS'), (0, 'FLAT_POINTS')):
        coordinates = ' '.join(f'({int(t)},{value:.3f})' for t, value in fig[width].items())
        template = template.replace(tag, coordinates)
    (WORK/'rq5_passband_plot.tex').write_text(template)
    metrics=pd.read_csv(WORK/'feature_summary.csv')
    readings=metrics[(metrics.scheme=='within_device') & ~metrics.feature.str.endswith('_pair')]
    assert len(readings)==7
    print(readings[['feature','extra_errors_per_million']].sort_values('extra_errors_per_million',ascending=False).to_string(index=False))
    print('Matched archived grouped results, paired scoring batches, selected-current breakdown and input sensitivities.')


if __name__ == '__main__':
    main()
