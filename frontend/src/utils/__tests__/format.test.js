import { describe, it, expect } from 'vitest';
import { formatProbability } from '../format';

describe('formatProbability', () => {
    it('writes a confident coding call in scientific notation instead of 0.0000', () => {
        expect(formatProbability(1.9108356390240555e-12)).toBe('1.91e-12');
        expect(formatProbability(1.089511533791665e-5)).toBe('1.09e-5');
    });

    it('keeps four decimals from 0.0001 upwards', () => {
        expect(formatProbability(0.9969)).toBe('0.9969');
        expect(formatProbability(0.0001)).toBe('0.0001');
    });

    it('writes a true zero as zero, not as an exponent', () => {
        expect(formatProbability(0)).toBe('0.0000');
    });

    it('survives a missing or unparseable value', () => {
        expect(formatProbability(undefined)).toBe('0.0000');
        expect(formatProbability('not a number')).toBe('0.0000');
    });
});
