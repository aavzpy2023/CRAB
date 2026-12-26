// @vitest-environment jsdom
import React from 'react';
import { render, screen, fireEvent } from '@testing-library/react';
import { describe, it, expect } from 'vitest';
import { ResultsTable } from '../ResultsTable';

const LONG_ID =
    'ENSB:OBGIsqZE1nXr0WU|Xanthomonas_campestris_pv_musacearum_ncppb_4379_gca_000277895.ASM27789v2.ncrna.fa_strain1.fa';

describe('ResultsTable', () => {
    it('truncates a long ID in the cell and keeps the full one reachable', () => {
        render(
            <ResultsTable
                data={[{ id: LONG_ID, classification: 'ncRNA', probability: 1 }]}
                searchHandlers={{ search: '', setSearch: () => {} }}
                paginationHandlers={{ currentPage: 1, totalPages: 1, setPage: () => {} }}
            />
        );

        const cell = screen.getByTitle(LONG_ID);
        expect(cell.style.textOverflow).toBe('ellipsis');
        expect(cell.style.overflow).toBe('hidden');
        expect(cell.style.whiteSpace).toBe('nowrap');

        fireEvent.click(cell);
        const header = screen.getByText('Full Header:').parentElement;
        expect(header.textContent).toContain(LONG_ID);
    });
});
