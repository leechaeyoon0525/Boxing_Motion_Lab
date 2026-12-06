using System.Collections.Generic;
using UnityEngine;

[DisallowMultipleComponent]
[DefaultExecutionOrder(1000)]
public class BoxingFistPose : MonoBehaviour
{
    [Range(0f, 1f)] public float fistStrength = 0.9f;
    public bool reverseCurl = false;
    [Range(0f, 40f)] public float thumbOpposition = 25f;

    private sealed class FingerJoint
    {
        public Transform bone;
        public Quaternion rest;
        public float curl;
        public float opposition;
    }

    private readonly List<FingerJoint> joints = new List<FingerJoint>();

    private void Awake()
    {
        var transforms = new Dictionary<string, Transform>();
        foreach (Transform t in GetComponentsInChildren<Transform>(true))
        {
            string boneName = t.name;
            int separator = boneName.LastIndexOf(':');
            if (separator >= 0) boneName = boneName.Substring(separator + 1);
            if (!transforms.ContainsKey(boneName)) transforms.Add(boneName, t);
        }

        string[] fingers = { "Index", "Middle", "Ring", "Pinky" };
        float[] angles = { 75f, 95f, 60f };
        float[] thumbAngles = { 20f, 35f, 30f };
        foreach (string side in new[] { "Left", "Right" })
        {
            foreach (string finger in fingers)
            {
                for (int i = 0; i < 3; i++)
                    Register(transforms, side + "Hand" + finger + (i + 1), angles[i], 0f);
            }
            for (int i = 0; i < 3; i++)
                Register(transforms, side + "HandThumb" + (i + 1), thumbAngles[i],
                         i == 0 ? (side == "Left" ? 1f : -1f) : 0f);
        }

        if (joints.Count != 30)
            Debug.LogWarning("BoxingFistPose: found " + joints.Count + "/30 finger bones. Attach to the Ch03 character root.", this);
        else
            Debug.Log("BoxingFistPose: 30 finger bones found.", this);
    }

    private void Register(Dictionary<string, Transform> transforms, string name, float curl, float opposition)
    {
        Transform bone;
        if (!transforms.TryGetValue(name, out bone)) return;
        joints.Add(new FingerJoint { bone = bone, rest = bone.localRotation, curl = curl, opposition = opposition });
    }

    private void LateUpdate()
    {
        float strength = Mathf.Clamp01(fistStrength);
        float sign = reverseCurl ? -1f : 1f;
        foreach (FingerJoint j in joints)
        {
            if (j.bone == null) continue;
            Quaternion opposition = Quaternion.AngleAxis(j.opposition * thumbOpposition * strength, Vector3.forward);
            Quaternion bend = Quaternion.AngleAxis(j.curl * strength * sign, Vector3.right);
            j.bone.localRotation = j.rest * opposition * bend;
        }
    }

    private void OnDisable()
    {
        foreach (FingerJoint j in joints)
            if (j.bone != null) j.bone.localRotation = j.rest;
    }
}
