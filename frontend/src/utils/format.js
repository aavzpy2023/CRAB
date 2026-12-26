/**
 * How a predicted probability is written, on screen and in the exported files alike.
 *
 * P(ncRNA) of a confident coding call runs down to 1e-12, and four decimals print every
 * one of them as 0.0000, which reads as a missing prediction rather than a certain one.
 * Below 0.0001 the value is therefore given in scientific notation; above it, the four
 * decimals the tutorial and the paper use.
 *
 * @param {number|string} value
 * @returns {string}
 */
export const formatProbability = (value) => {
    const p = Number(value);
    if (!Number.isFinite(p)) return '0.0000';
    if (p > 0 && p < 0.0001) return p.toExponential(2);
    return p.toFixed(4);
};
