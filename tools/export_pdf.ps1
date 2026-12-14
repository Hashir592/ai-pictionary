# Turn the Word report into a PDF with Microsoft Word (also fills in the table of contents).
param([string]$Docx, [string]$Pdf)
$ErrorActionPreference = "Stop"
$word = New-Object -ComObject Word.Application
$word.Visible = $false
$word.DisplayAlerts = 0
try {
    $document = $word.Documents.Open($Docx)
    foreach ($toc in $document.TablesOfContents) { $toc.Update() }
    $document.Save()
    $document.ExportAsFixedFormat($Pdf, 17)    # 17 = PDF
    Write-Output ("pages: " + $document.ComputeStatistics(2))
    $document.Close($false)
}
finally {
    $word.Quit()
}
