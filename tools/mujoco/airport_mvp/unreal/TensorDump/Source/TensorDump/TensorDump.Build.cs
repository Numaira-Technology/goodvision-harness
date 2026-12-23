using UnrealBuildTool;

public class TensorDump : ModuleRules
{
	public TensorDump(ReadOnlyTargetRules Target) : base(Target)
	{
		PCHUsage = PCHUsageMode.UseExplicitOrSharedPCHs;
		PublicDependencyModuleNames.AddRange(new[] { "Core", "CoreUObject", "Engine" });
		PrivateDependencyModuleNames.AddRange(new[] { "HairStrandsCore", "RenderCore", "RHI" });
	}
}
