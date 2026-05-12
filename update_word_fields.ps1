param(
    [Parameter(Mandatory = $true)]
    [string]$DocumentPath
)

$wdCollapseStart = 1
$wdSectionBreakNextPage = 2
$wdAlignPageNumberCenter = 1
$wdPageNumberStyleArabic = 0
$wdPageNumberStyleUppercaseRoman = 1
$wdOutlineLevelBodyText = 10
$wdLineSpaceExactly = 4

function Get-ParagraphIndexByText {
    param(
        [Parameter(Mandatory = $true)]$Document,
        [Parameter(Mandatory = $true)][string]$Text
    )

    for ($i = 1; $i -le $Document.Paragraphs.Count; $i++) {
        $content = ($Document.Paragraphs.Item($i).Range.Text -replace "`r", '').Trim()
        if ($content -eq $Text) {
            return $i
        }
    }
    return 0
}

function Remove-ImmediatePageBreakParagraphBefore {
    param(
        [Parameter(Mandatory = $true)]$Document,
        [Parameter(Mandatory = $true)][int]$ParagraphIndex
    )

    $idx = $ParagraphIndex - 1
    if ($idx -ge 1) {
        $text = $Document.Paragraphs.Item($idx).Range.Text
        if ($text -eq [string][char]12 -or $text -eq ([string][char]12 + [string][char]13)) {
            $Document.Paragraphs.Item($idx).Range.Delete() | Out-Null
            $ParagraphIndex--
        }
    }
    return $ParagraphIndex
}

function Clear-HeaderFooterContent {
    param([Parameter(Mandatory = $true)]$Section)

    $Section.PageSetup.OddAndEvenPagesHeaderFooter = $false
    $Section.PageSetup.DifferentFirstPageHeaderFooter = $false

    foreach ($slot in 1, 2, 3) {
        try {
            $Section.Headers.Item($slot).LinkToPrevious = $false
            if ($Section.Headers.Item($slot).Exists) {
                for ($i = $Section.Headers.Item($slot).Range.Fields.Count; $i -ge 1; $i--) {
                    $Section.Headers.Item($slot).Range.Fields.Item($i).Delete()
                }
                $Section.Headers.Item($slot).Range.Text = ''
            }
        } catch {}

        try {
            $Section.Footers.Item($slot).LinkToPrevious = $false
            if ($Section.Footers.Item($slot).Exists) {
                for ($i = $Section.Footers.Item($slot).Range.Fields.Count; $i -ge 1; $i--) {
                    $Section.Footers.Item($slot).Range.Fields.Item($i).Delete()
                }
                $Section.Footers.Item($slot).Range.Text = ''
            }
        } catch {}
    }
}

function Set-SectionPageNumber {
    param(
        [Parameter(Mandatory = $true)]$Section,
        [Parameter(Mandatory = $true)][int]$NumberStyle,
        [Parameter(Mandatory = $true)][int]$StartNumber
    )

    $footer = $Section.Footers.Item(1)
    $footer.LinkToPrevious = $false
    $footer.Range.Text = ''
    $footer.Range.ParagraphFormat.Alignment = $wdAlignPageNumberCenter
    $footer.PageNumbers.RestartNumberingAtSection = $true
    $footer.PageNumbers.StartingNumber = $StartNumber
    $footer.PageNumbers.NumberStyle = $NumberStyle
    $null = $footer.PageNumbers.Add($wdAlignPageNumberCenter)
    $footer.PageNumbers.RestartNumberingAtSection = $true
    $footer.PageNumbers.StartingNumber = $StartNumber
    $footer.PageNumbers.NumberStyle = $NumberStyle
}

function Try-GetStyle {
    param(
        [Parameter(Mandatory = $true)]$Document,
        [Parameter(Mandatory = $true)][string]$Name
    )

    try {
        return $Document.Styles.Item($Name)
    } catch {
        return $null
    }
}

function Set-TocStyle {
    param(
        [Parameter(Mandatory = $true)]$Style,
        [Parameter(Mandatory = $true)][double]$FontSize,
        [Parameter(Mandatory = $true)][double]$LeftIndentCm
    )

    $Style.Font.NameFarEast = '宋体'
    $Style.Font.Name = 'Times New Roman'
    $Style.Font.Size = $FontSize
    $Style.Font.Bold = $false
    $Style.Font.Underline = 0
    $Style.ParagraphFormat.LeftIndent = $LeftIndentCm * 28.35
    $Style.ParagraphFormat.FirstLineIndent = 0
    $Style.ParagraphFormat.SpaceBefore = 0
    $Style.ParagraphFormat.SpaceAfter = 0
    $Style.ParagraphFormat.LineSpacingRule = $wdLineSpaceExactly
    $Style.ParagraphFormat.LineSpacing = 20
}

function Apply-TocStyles {
    param([Parameter(Mandatory = $true)]$Document)

    $style1 = Try-GetStyle -Document $Document -Name 'TOC 1'
    $style2 = Try-GetStyle -Document $Document -Name 'TOC 2'
    $style3 = Try-GetStyle -Document $Document -Name 'TOC 3'
    if ($style1) { Set-TocStyle -Style $style1 -FontSize 12 -LeftIndentCm 0.00 }
    if ($style2) { Set-TocStyle -Style $style2 -FontSize 12 -LeftIndentCm 0.74 }
    if ($style3) { Set-TocStyle -Style $style3 -FontSize 12 -LeftIndentCm 1.48 }

    $hyperlink = Try-GetStyle -Document $Document -Name 'Hyperlink'
    if ($hyperlink) {
        $hyperlink.Font.Color = 0
        $hyperlink.Font.Underline = 0
    }
}

function Set-TocParagraphFormat {
    param(
        [Parameter(Mandatory = $true)]$Paragraph,
        [Parameter(Mandatory = $true)][double]$FontSize,
        [Parameter(Mandatory = $true)][double]$LeftIndentCm
    )

    $Paragraph.Range.Font.NameFarEast = '宋体'
    $Paragraph.Range.Font.Name = 'Times New Roman'
    $Paragraph.Range.Font.Size = $FontSize
    $Paragraph.Range.Font.Bold = $false
    $Paragraph.Range.Font.Underline = 0
    $Paragraph.Range.Font.Color = 0

    $Paragraph.Range.ParagraphFormat.LeftIndent = $LeftIndentCm * 28.35
    $Paragraph.Range.ParagraphFormat.FirstLineIndent = 0
    $Paragraph.Range.ParagraphFormat.SpaceBefore = 0
    $Paragraph.Range.ParagraphFormat.SpaceAfter = 0
    $Paragraph.Range.ParagraphFormat.LineSpacingRule = $wdLineSpaceExactly
    $Paragraph.Range.ParagraphFormat.LineSpacing = 20
}

function Normalize-TocParagraphs {
    param([Parameter(Mandatory = $true)]$Document)

    if ($Document.TablesOfContents.Count -eq 0) {
        return
    }

    for ($i = 1; $i -le $Document.TablesOfContents.Count; $i++) {
        $toc = $Document.TablesOfContents.Item($i)
        try { $toc.UseHyperlinks = $false } catch {}
        try { $toc.RightAlignPageNumbers = $true } catch {}

        for ($j = 1; $j -le $toc.Range.Paragraphs.Count; $j++) {
            $paragraph = $toc.Range.Paragraphs.Item($j)
            $text = ($paragraph.Range.Text -replace "`r", '').Trim()
            if ([string]::IsNullOrWhiteSpace($text)) {
                continue
            }

            $leftIndent = 0.0
            if ($text -match '^\d+\.\d+\.\d+') {
                $leftIndent = 1.48
            }
            elseif ($text -match '^\d+\.\d+') {
                $leftIndent = 0.74
            }

            Set-TocParagraphFormat -Paragraph $paragraph -FontSize 12 -LeftIndentCm $leftIndent
        }
    }
}

function Normalize-FigureAndTableLayout {
    param([Parameter(Mandatory = $true)]$Document)

    foreach ($table in $Document.Tables) {
        foreach ($row in $table.Rows) {
            try { $row.AllowBreakAcrossPages = $false } catch {}
            try { $row.HeadingFormat = ($row.Index -eq 1) } catch {}
        }
    }

    foreach ($para in $Document.Paragraphs) {
        $text = ($para.Range.Text -replace "`r", '').Trim()
        try {
            if ($para.OutlineLevel -lt $wdOutlineLevelBodyText) {
                $para.Format.KeepWithNext = $true
                $para.Format.KeepTogether = $true
                continue
            }
        } catch {}

        if ($para.Range.InlineShapes.Count -gt 0) {
            $para.Format.KeepWithNext = $true
            $para.Format.KeepTogether = $true
            continue
        }

        if ($text -match '^图\d+-\d+\s{1,2}' -or $text -match '^表\d+-\d+\s{1,2}') {
            $para.Format.KeepWithNext = $true
            $para.Format.KeepTogether = $true
            continue
        }
    }
}

$resolved = Resolve-Path -Path $DocumentPath -ErrorAction Stop
$word = $null
$doc = $null

try {
    $word = New-Object -ComObject Word.Application
    $word.Visible = $false
    $word.DisplayAlerts = 0

    $doc = $word.Documents.Open($resolved.Path, $false, $false)

    $abstractTitle = ([char]0x6458) + ' ' + ([char]0x8981)
    $chapter1Title = ([char]0x7B2C) + '1' + ([char]0x7AE0) + '  ' + ([char]0x7EEA) + ([char]0x8BBA)

    $abstractIdx = Get-ParagraphIndexByText -Document $doc -Text $abstractTitle
    if ($abstractIdx -gt 0) {
        $abstractParagraph = $doc.Paragraphs.Item($abstractIdx)
        if ($doc.Sections.Count -lt 3 -and $abstractParagraph.Range.Sections.Item(1).Index -eq 1) {
            $abstractRange = $abstractParagraph.Range
            $abstractRange.Collapse($wdCollapseStart)
            $abstractRange.InsertBreak($wdSectionBreakNextPage)
        }
    }

    $doc.Repaginate()

    $chapterIdx = Get-ParagraphIndexByText -Document $doc -Text $chapter1Title
    if ($chapterIdx -gt 0) {
        $chapterParagraph = $doc.Paragraphs.Item($chapterIdx)
        if ($doc.Sections.Count -lt 3 -and $chapterParagraph.Range.Sections.Item(1).Index -eq 2) {
            $chapterIdx = Remove-ImmediatePageBreakParagraphBefore -Document $doc -ParagraphIndex $chapterIdx
            $chapterRange = $doc.Paragraphs.Item($chapterIdx).Range
            $chapterRange.Collapse($wdCollapseStart)
            $chapterRange.InsertBreak($wdSectionBreakNextPage)
        }
    }

    foreach ($section in $doc.Sections) {
        Clear-HeaderFooterContent -Section $section
    }

    if ($doc.Sections.Count -ge 2) {
        Set-SectionPageNumber -Section $doc.Sections.Item(2) -NumberStyle $wdPageNumberStyleUppercaseRoman -StartNumber 1
    }
    if ($doc.Sections.Count -ge 3) {
        Set-SectionPageNumber -Section $doc.Sections.Item(3) -NumberStyle $wdPageNumberStyleArabic -StartNumber 1
    }

    $doc.Repaginate()
    $null = $doc.Fields.Update()

    if ($doc.TablesOfContents.Count -gt 0) {
        for ($i = 1; $i -le $doc.TablesOfContents.Count; $i++) {
            $toc = $doc.TablesOfContents.Item($i)
            $toc.UseHeadingStyles = $true
            $toc.UpperHeadingLevel = 1
            $toc.LowerHeadingLevel = 3
            $toc.Update()
            $toc.UpdatePageNumbers()
        }
    }

    $doc.Repaginate()
    $null = $doc.Fields.Update()
    Apply-TocStyles -Document $doc
    Normalize-TocParagraphs -Document $doc
    Normalize-FigureAndTableLayout -Document $doc
    $doc.Repaginate()
    $doc.Save()
    Write-Output "WORD_FIELDS_UPDATED"
}
catch {
    Write-Error "更新 Word 目录/字段失败: $($_.Exception.Message)"
    exit 1
}
finally {
    if ($doc -ne $null) {
        try { $doc.Close($false) | Out-Null } catch {}
        try { [void][System.Runtime.InteropServices.Marshal]::ReleaseComObject($doc) } catch {}
    }

    if ($word -ne $null) {
        try { $word.Quit() } catch {}
        try { [void][System.Runtime.InteropServices.Marshal]::ReleaseComObject($word) } catch {}
    }

    [GC]::Collect()
    [GC]::WaitForPendingFinalizers()
}
