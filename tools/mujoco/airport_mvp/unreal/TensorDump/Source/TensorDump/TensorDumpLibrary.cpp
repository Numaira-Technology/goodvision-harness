#include "TensorDumpLibrary.h"

#include "Engine/SkinnedAsset.h"
#include "GroomAsset.h"
#include "HAL/FileManager.h"
#include "HairStrandsDatas.h"
#include "Modules/ModuleManager.h"
#include "Rendering/SkeletalMeshRenderData.h"

IMPLEMENT_MODULE(FDefaultModuleImpl, TensorDump)

namespace
{
/** https://github.com/huggingface/safetensors#format */
class FSafetensors
{
public:
	template <typename T>
	void Add(const FString& Name, const TCHAR* Type, const TArray<T>& Values, int32 Columns = 1)
	{
		const int64 Start = Bytes.Num();
		Bytes.Append(reinterpret_cast<const uint8*>(Values.GetData()), int64(Values.Num()) * sizeof(T));
		Header += FString::Printf(
			TEXT("\"%s\":{\"dtype\":\"%s\",\"shape\":[%d,%d],\"data_offsets\":[%lld,%lld]},"),
			*Name, Type, Values.Num() / Columns, Columns, Start, Bytes.Num());
	}

	bool Save(const FString& Path, const FString& Names = FString())
	{
		const FString Text = FString::Printf(TEXT("{%s\"__metadata__\":{\"bones\":\"%s\"}}"), *Header, *Names);
		const FTCHARToUTF8 Utf8(*Text);
		TUniquePtr<FArchive> File(IFileManager::Get().CreateFileWriter(*Path));
		if (!File)
		{
			return false;
		}
		uint64 Length = Utf8.Length();
		*File << Length;
		File->Serialize(const_cast<ANSICHAR*>(Utf8.Get()), Length);
		File->Serialize(Bytes.GetData(), Bytes.Num());
		return File->Close();
	}

private:
	FString Header;
	TArray64<uint8> Bytes;
};
}

bool UTensorDumpLibrary::DumpGroom(const UGroomAsset* Groom, const FString& Path)
{
	if (!Groom)
	{
		return false;
	}
	FSafetensors File;
	for (int32 Group = 0; Group < Groom->GetNumHairGroups(); ++Group)
	{
		FHairStrandsDatas Strands, Guides;
		if (!Groom->GetHairStrandsDatas(Group, Strands, Guides))
		{
			return false;
		}
		TArray<float> Points;
		for (const FVector3f& P : Strands.StrandsPoints.PointsPosition)
		{
			Points.Append({P.X, P.Y, P.Z});
		}
		File.Add(FString::Printf(TEXT("%d.counts"), Group), TEXT("U16"), Strands.StrandsCurves.CurvesCount);
		// Keeps the 32-bit tensors aligned for readers that map the file.
		if (Strands.StrandsCurves.CurvesCount.Num() % 2)
		{
			File.Add(FString::Printf(TEXT("%d.pad"), Group), TEXT("U16"), TArray<uint16>{0});
		}
		File.Add(FString::Printf(TEXT("%d.points"), Group), TEXT("F32"), Points, 3);
		File.Add(FString::Printf(TEXT("%d.radii"), Group), TEXT("F32"), Strands.StrandsPoints.PointsRadius);
	}
	return File.Save(Path);
}

bool UTensorDumpLibrary::DumpMesh(const USkinnedAsset* Asset, const FString& Path)
{
	const FSkeletalMeshRenderData* Render = Asset ? Asset->GetResourceForRendering() : nullptr;
	if (!Render || Render->LODRenderData.IsEmpty())
	{
		return false;
	}
	const FSkeletalMeshLODRenderData& Lod = Render->LODRenderData[0];
	const FPositionVertexBuffer& Positions = Lod.StaticVertexBuffers.PositionVertexBuffer;
	const FStaticMeshVertexBuffer& Surface = Lod.StaticVertexBuffers.StaticMeshVertexBuffer;
	const FSkinWeightVertexBuffer& Skin = *Lod.GetSkinWeightVertexBuffer();
	const int32 Count = Positions.GetNumVertices();
	const int32 Influences = Skin.GetMaxBoneInfluences();
	if (!Positions.GetVertexData() || !Surface.GetTexCoordData() || !Skin.GetDataVertexBuffer()->GetWeightData())
	{
		return false;
	}
	TArray<float> Points, Uvs, Weights;
	for (int32 Vertex = 0; Vertex < Count; ++Vertex)
	{
		const FVector3f P = Positions.VertexPosition(Vertex);
		const FVector2f Uv = Surface.GetVertexUV(Vertex, 0);
		Points.Append({P.X, P.Y, P.Z});
		Uvs.Append({Uv.X, Uv.Y});
	}
	TArray<uint32> Triangles, Materials, Bones;
	Lod.MultiSizeIndexContainer.GetIndexBuffer(Triangles);
	Materials.SetNumZeroed(Triangles.Num() / 3);
	Bones.SetNumZeroed(Count * Influences);
	Weights.SetNumZeroed(Count * Influences);
	for (const FSkelMeshRenderSection& Section : Lod.RenderSections)
	{
		for (uint32 T = 0; T < Section.NumTriangles; ++T)
		{
			Materials[Section.BaseIndex / 3 + T] = Section.MaterialIndex;
		}
		// Weights name bones by their place in the section's own list.
		for (uint32 Vertex = Section.BaseVertexIndex; Vertex < Section.BaseVertexIndex + Section.NumVertices; ++Vertex)
		{
			for (int32 I = 0; I < Influences; ++I)
			{
				const uint16 Weight = Skin.GetBoneWeight(Vertex, I);
				if (Weight)
				{
					Bones[Vertex * Influences + I] = Section.BoneMap[Skin.GetBoneIndex(Vertex, I)];
					Weights[Vertex * Influences + I] = Weight / 65535.0f;
				}
			}
		}
	}
	TArray<FString> Names;
	TArray<int32> Parents;
	TArray<float> Joints;
	TArray<FTransform> Pose = Asset->GetRefSkeleton().GetRefBonePose();
	for (const FMeshBoneInfo& Bone : Asset->GetRefSkeleton().GetRefBoneInfo())
	{
		const int32 Index = Names.Add(Bone.Name.ToString());
		Parents.Add(Bone.ParentIndex);
		if (Bone.ParentIndex >= 0)
		{
			Pose[Index] *= Pose[Bone.ParentIndex];
		}
		const FVector Joint = Pose[Index].GetLocation();
		Joints.Append({float(Joint.X), float(Joint.Y), float(Joint.Z)});
	}
	FSafetensors File;
	File.Add(TEXT("points"), TEXT("F32"), Points, 3);
	File.Add(TEXT("uvs"), TEXT("F32"), Uvs, 2);
	File.Add(TEXT("triangles"), TEXT("U32"), Triangles, 3);
	File.Add(TEXT("materials"), TEXT("U32"), Materials);
	File.Add(TEXT("bones"), TEXT("U32"), Bones, Influences);
	File.Add(TEXT("weights"), TEXT("F32"), Weights, Influences);
	File.Add(TEXT("parents"), TEXT("I32"), Parents);
	File.Add(TEXT("joints"), TEXT("F32"), Joints, 3);
	return File.Save(Path, FString::Join(Names, TEXT(" ")));
}
