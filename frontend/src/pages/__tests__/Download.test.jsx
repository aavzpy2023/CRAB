import React from 'react';
import { render, screen } from '@testing-library/react';
import { describe, it, expect } from 'vitest';
import Download from '../Download';

describe('Download Page Fractality', () => {
    it('renders download links correctly pointing to static bundles', () => {
        render(<Download />);
        
        // Assert Standalone CLI link
        const cliLink = screen.getByRole('link', { name: /Download CLI/i });
        expect(cliLink.getAttribute('href')).toBe('/standalone.zip');
        expect(cliLink.getAttribute('download')).toBe('standalone.zip');

        // Assert Sample Datasets link
        const samplesLink = screen.getByRole('link', { name: /Download Sample Data/i });
        expect(samplesLink.getAttribute('href')).toBe('/samples.zip');
        expect(samplesLink.getAttribute('download')).toBe('samples.zip');
    });
});