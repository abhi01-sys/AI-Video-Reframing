"""Chapter 113.4: audit existing reports; never authorize rendering."""
import argparse
import hashlib
import json
from pathlib import Path

# Each pair is (total, passed); flags are stage-specific, not historical readiness.
SPECS = {
 'structural_validation_test': ('9.8.2', [('offline_tests','passed_offline_tests'),('integration_tests','passed_integration_tests')], ['structural_validation_passed']),
 'semantic_plan_validation_test': ('9.8.3', [('offline_tests','passed_offline_tests'),('real_metadata_tests','passed_real_metadata_tests'),('integration_tests','passed_integration_tests')], ['semantic_validation_passed']),
 'geometry_execution_validation_test': ('9.8.4', [], ['geometry_execution_validation_passed']),
 'error_classification_test': ('9.8.5', [], []),
 'automatic_plan_repair_test': ('9.8.6', [('offline_tests','passed_offline_tests'),('split_screen_safety_tests','passed_split_screen_safety_tests'),('combined_fault_tests','passed_combined_fault_tests'),('real_experiments','passed_real_experiments')], ['automatic_plan_repair_passed']),
 'intelligent_fallback_test': ('9.8.7', [('offline_tests','passed_offline_tests'),('real_experiments','passed_real_experiments')], ['initial_safety_tests_passed']),
 'fallback_robustness_benchmark': ('9.8.7', [('total_experiments','passed_experiments')], ['single_subject_fallback_verified']),
 'multi_subject_fallback_benchmark': ('9.8.7.4', [('total_experiments','passed_experiments')], ['multi_subject_positive_recovery_verified','all_required_transitions_verified']),
 'integrated_recovery_benchmark': ('9.8.8.2', [('total_experiments','passed_experiments')], []),
 'recovery_safety_benchmark': ('9.8.8.3', [('total_experiments','passed_experiments')], ['required_categories_covered','ready_for_final_report']),
}
LIMITATIONS = ['Report audit only; source benchmarks are not rerun.', 'Mixed-layout trajectories and real-video integrated positive fallback remain unverified.', 'Repeated fixtures and trajectories are not independent videos.', 'Rendering and production execution remain unauthorized.', 'Geometry and classification reports require their own source-specific schema review before full phase sign-off.']

def audit(path, name):
    phase, pairs, flags = SPECS[name]
    raw = path.read_bytes()
    data = json.loads(raw)
    s = data['summary']
    checks = {'phase': data.get('phase') == phase,
              'execution_disabled': s.get('production_execution_authorized') is False,
              'rendering_unverified': s.get('rendering_verified') is False}
    for total, passed in pairs:
        checks[total] = type(s.get(total)) is int and s[total] > 0 and type(s.get(passed)) is int and s[passed] == s[total]
    for flag in flags:
        checks[flag] = s.get(flag) is True
    for key in ('failed_experiments','unsafe_acceptances','input_mutations','baseline_mutations','input_or_baseline_mutations','candidate_generation_errors'):
        if key in s:
            checks[key] = type(s[key]) is int and s[key] == 0
    if 'total_checks' in s:
        checks['check_counts'] = type(s['total_checks']) is int and s['total_checks'] > 0 and s.get('passed_checks') == s['total_checks']
    records = data.get('experiments', data.get('experiment_results'))
    if 'total_experiments' in s:
        checks['record_count'] = isinstance(records,list) and len(records) == s['total_experiments']
        if isinstance(records,list):
            checks['record_passes'] = all(r.get('passed') is True for r in records)
            if all(isinstance(r.get('checks'),dict) for r in records):
                values = [v for r in records for v in r['checks'].values()]
                checks['record_checks'] = len(values) == s.get('total_checks') and all(v is True for v in values)
    if name == 'automatic_plan_repair_test':
        for a,b in [('repair_cases','successful_repairs'),('non_repairable_cases','correctly_blocked_cases'),('valid_baseline_cases','unchanged_valid_baselines')]:
            checks[a] = type(s.get(a)) is int and s[a]>0 and s.get(b)==s[a]
    if name in ('fallback_robustness_benchmark','multi_subject_fallback_benchmark'):
        checks['positive_recovery'] = type(s.get('positive_recovery_tests')) is int and s['positive_recovery_tests']>0 and s.get('successful_recoveries')==s['positive_recovery_tests']
    if name == 'integrated_recovery_benchmark':
        checks['integrated_fallback'] = s.get('actual_status_distribution',{}).get('fallback_selected',0)>0
    if name == 'recovery_safety_benchmark':
        checks['safety_categories'] = all(s.get('category_counts',{}).get(k,0)>0 for k in ('real_baseline','real_repair','real_rejection','single_subject','rollback','exception'))
    return {'source':str(path),'sha256':hashlib.sha256(raw).hexdigest(),'summary':s,'checks':checks,'passed':all(checks.values()),'schema_review_pending':not bool(pairs)}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input-dir',type=Path,default=Path('output'))
    p.add_argument('--output-dir',type=Path,default=Path('output'))
    p.add_argument('--corrected-upload-names',action='store_true',help='Use explicit (1) corrected copies for archived uploads only.')
    args=p.parse_args()
    results={}
    for name in SPECS:
        suffix='(1)' if args.corrected_upload_names and name in ('automatic_plan_repair_test','fallback_robustness_benchmark') else ''
        path=args.input_dir/(name+suffix+'.json')
        try: results[name]=audit(path,name)
        except (OSError,ValueError,KeyError,TypeError,AttributeError) as e: results[name]={'source':str(path),'passed':False,'error':str(e)}
    core=['automatic_plan_repair_test','fallback_robustness_benchmark','multi_subject_fallback_benchmark','integrated_recovery_benchmark','recovery_safety_benchmark']
    totals=[(results[n].get('summary',{}).get('real_experiments' if i==0 else 'total_experiments'),results[n].get('summary',{}).get('passed_real_experiments' if i==0 else 'passed_experiments')) for i,n in enumerate(core)]
    core_ok=all(results[n]['passed'] for n in core)
    report={'phase':'9.8.8.4','summary':{'source_reports':len(results),'passed_report_audits':sum(r['passed'] for r in results.values()),'core_recovery_audits_passed':core_ok,'core_experiments':sum(a for a,b in totals) if all(type(a) is int for a,b in totals) else None,'core_passed_experiments':sum(b for a,b in totals) if all(type(b) is int for a,b in totals) else None,'ready_for_agent_integration':False,'production_execution_authorized':False,'rendering_verified':False},'reports':results,'limitations':LIMITATIONS}
    args.output_dir.mkdir(parents=True,exist_ok=True)
    (args.output_dir/'final_validation_recovery_report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    lines=['# Final validation and recovery report','', '| Source | Audit |','|---|---|']
    for n,r in results.items(): lines.append(f"| {n} | {'PASS' if r['passed'] else 'BLOCKED'}{' (schema review pending)' if r.get('schema_review_pending') else ''} |")
    lines+=['','## Summary','']+[f'- {k}: {v}' for k,v in report['summary'].items()]+['','## Limitations','']+['- '+x for x in LIMITATIONS]
    (args.output_dir/'final_validation_recovery_report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps(report['summary'],indent=2))
    for n,r in results.items():
        if not r['passed']: print(n,r.get('error') or [k for k,v in r['checks'].items() if not v])
    return 0 if core_ok else 1

if __name__=='__main__':
    raise SystemExit(main())
