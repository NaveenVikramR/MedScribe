Add-Type -AssemblyName System.Speech

$plan = Get-Content -Raw "eval_data\corpus_audio\synthesis_plan.json" | ConvertFrom-Json
$synth = New-Object System.Speech.Synthesis.SpeechSynthesizer

$count = 0
foreach ($case in $plan) {
    $outPath = "eval_data\corpus_audio\$($case.case_id).wav"
    $synth.SetOutputToWaveFile($outPath)
    $synth.Rate = $case.rate

    foreach ($turn in $case.turns) {
        if ($turn.voice -eq "David") {
            $synth.SelectVoice("Microsoft David Desktop")
        } else {
            $synth.SelectVoice("Microsoft Zira Desktop")
        }
        $synth.Speak($turn.text)
    }

    $synth.SetOutputToNull()
    $count++
    Write-Host "[$count/$($plan.Count)] Generated $outPath"
}

$synth.Dispose()
Write-Host "`nDone. $count audio files generated."
