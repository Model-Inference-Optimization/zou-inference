# Bounded negative file lookup

Local-only candidate. Source `task4_agentx_negative_lookup.py`;4CPUgroupspass. RootownsGPU/serviceexecution.

For a new isolated diskbufferedgeneration replace ONLY tier type `AgentXBufferedFileSystemTierManager` with `AgentXNegativeProbeFileSystemTierManager`, module_path with `task4_agentx_negative_lookup`, add negative_probe_max64 and negative_probe_budget_ms2. Allroot/backpressure/threads/locality/nativeCPU config unchanged. Add thisisolateddirectorytoPYTHONPATHbeforeexistingcacheoverlayandpinallnative/candidatebytes innewlaunchmanifest. Do notmodifycurrentrunlockedsources.

Do not apply this class directly to the separate RAMtier: it inherits existing bufferedFS, not RAMguard subclass, and would skip RAM-specific stride/guard checks. That composition needs an exact subclass/mixin and actualnativefactoryqualification before rootuse.

Each new unresolvedpendingkey gets an actual os.stat under64probe/2msaggregate per-schedulerstep budget. TrueFileNotFoundError becomes MISS before a native asyncRETRY barrier; existingfiles/errors/inflight/budgetfallthrough retainnativeasync. Falseverdict caches followexactnativerequestlifecycle and newer-storegenerationinvalidation. NativeactualKVread/write/hash/SWA/promotion/accountingunchanged. A metadata syscallcanblockbeyondbudget;2msisnotapreemptivedeadline. Restricthypothesistolocaltmpfs/NVMe; benchmarktotalsmayregressonslowmetadata.

ActualSecondaryTierFactory andtwoKVgroupCPUrestore/generation/partialfailuregate nowpassed inactualvenv; se native-factory-evidence.json. RealGPU/SWA/fulloutputgate andmatchedloadedA/B stillrequired, thenunchangedofficialAgentXC64. No performanceclaim. verify_cpu.py usesbyte-exactnativeAsyncLookupManager andnative_maximal_prefix_lookupfunction; run_native_factory_cpu.py separatelyusesactualnativeFactory/FS/tieringmanager/CLI. GPUoutputsuntested.


Builder `build_config.py` accepts only exact reviewed config bytes SHA53eac70fc122ebbee343e58fdcef3696d053c4044bd9d872a7eb5a73bcf43327 from the combo-v2 parent. It inserts negative-lookup AFTERcombo-v2/startup andcombo-v2modules but BEFOREcacheoverlay; no candidate sitecustomize overrides nativebootstrap. Existing combo worker/bootstrap sourcepins remain unchanged. A fresh generation changes only tierclass/module/budget, ownFSroot/backpressureroot and evidencepaths. Example config-example.json is preparedonly. Deploymentusesproduction2filesinmanifest; include inrootnewlaunchsource-manifest andqualifyoriginalGPUgatebeforeformal.
