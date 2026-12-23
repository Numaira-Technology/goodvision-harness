#pragma once

#include "Kismet/BlueprintFunctionLibrary.h"

#include "TensorDumpLibrary.generated.h"

class UGroomAsset;
class USkinnedAsset;

UCLASS()
class UTensorDumpLibrary : public UBlueprintFunctionLibrary
{
	GENERATED_BODY()

public:
	/** Per hair group G: G.counts (points per strand), G.points (cm), G.radii. */
	UFUNCTION(BlueprintCallable, Category = "Tensor Dump")
	static bool DumpGroom(const UGroomAsset* Groom, const FString& Path);

	/**
	 * The finest level of detail: points (cm), uvs, triangles, materials (slot per
	 * triangle), bones and weights (per influence). Then the skeleton: parents and
	 * joints (cm, at rest), with the bone names in the metadata.
	 * Takes any skinned asset, so also a Chaos outfit, which has no FBX exporter.
	 */
	UFUNCTION(BlueprintCallable, Category = "Tensor Dump")
	static bool DumpMesh(const USkinnedAsset* Asset, const FString& Path);
};
