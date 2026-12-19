# Converts report\Final_Report.docx to PDF with Microsoft Word and refreshes the table of contents in the DOCX.
# Word works on a copy in the temp folder, in two separate sessions: (1) update the TOC and save, (2) export the PDF.
# (Doing both in one session, or working inside the project folder, hung on the author's machine.)
$dir = Split-Path -Parent $MyInvocation.MyCommand.Path
$work = Join-Path $env:TEMP "cv_report_build"
Remove-Item $work -Recurse -Force -ErrorAction SilentlyContinue
New-Item -ItemType Directory $work | Out-Null
$docx = Join-Path $work "Final_Report.docx"
$pdf = Join-Path $work "Final_Report.pdf"
Copy-Item (Join-Path $dir "Final_Report.docx") $docx

$phase1 = {
    param($f)
    $w = New-Object -ComObject Word.Application; $w.Visible = $false; $w.DisplayAlerts = 0
    try { $d = $w.Documents.Open($f, $false, $false); $d.TablesOfContents.Item(1).Update(); $d.Save(); $d.Close($false) } finally { $w.Quit() }
}
$phase2 = {
    param($f, $p)
    $w = New-Object -ComObject Word.Application; $w.Visible = $false; $w.DisplayAlerts = 0
    try { $d = $w.Documents.Open($f, $false, $true); $d.ExportAsFixedFormat($p, 17); "pages: " + $d.ComputeStatistics(2); $d.Close($false) } finally { $w.Quit() }
}
foreach ($step in @(@($phase1, @($docx)), @($phase2, @($docx, $pdf)))) {
    $job = Start-Job -ScriptBlock $step[0] -ArgumentList $step[1]
    if (Wait-Job $job -Timeout 120) { Receive-Job $job } else { Stop-Job $job; throw "Word timed out" }
}
Copy-Item $pdf (Join-Path $dir "Final_Report.pdf") -Force
Copy-Item $docx (Join-Path $dir "Final_Report.docx") -Force
