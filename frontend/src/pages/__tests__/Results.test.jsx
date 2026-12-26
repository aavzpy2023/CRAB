// @vitest-environment jsdom
import React from 'react';
import { render, screen, cleanup } from '@testing-library/react';
import { MemoryRouter } from 'react-router-dom';
import { afterEach, describe, it, expect } from 'vitest';
import Results from '../Results';

// A confident coding call scores P(ncRNA) near 1e-12. Those rows used to be filtered
// out as "did not resemble any organism", which also emptied the coding ZIP export.
const DATA = [
    { id: 'coding_1', sequence: 'ACGT', classification: 'coding_protein', probability: 1.9e-12 },
    { id: 'ncrna_1', sequence: 'ACGT', classification: 'ncRNA', probability: 0.9969 }
];

const renderWith = (data) =>
    render(
        <MemoryRouter initialEntries={[{ pathname: '/results', state: { data } }]}>
            <Results />
        </MemoryRouter>
    );

afterEach(cleanup);

describe('Results', () => {
    it('shows a row whose probability rounds to zero at four decimals', () => {
        renderWith(DATA);

        expect(screen.getByText('coding_1')).toBeDefined();
        expect(screen.queryByText(/did not resemble any organism/)).toBeNull();
    });

    it('keeps the coding export enabled when every coding call is a confident one', () => {
        renderWith(DATA);

        const button = screen.getByRole('button', { name: /Export Coding/i });
        expect(button.hasAttribute('disabled')).toBe(false);
    });
});
